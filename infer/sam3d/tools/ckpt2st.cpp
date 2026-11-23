// PyTorch 체크포인트(.ckpt · .pt = zip + pickle)를 safetensors 로 한 번 바꿈. pickle 을 실행하지 않고 텐서 자리만 읽음:
// 허용한 전역(torch._utils._rebuild_tensor_v2 · torch.*Storage · collections.OrderedDict)만 알아보고 나머지 전역은 거절.
// 쓰기: ckpt2st <in.ckpt> <out.safetensors> [접두사 거르기(선택, 맞는 이름만 · 접두사는 떼어 냄)]
// 중첩 dict 는 '.' 로 이어 붙인 이름. 텐서 간격이 연속이 아니면 연속으로 복사.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const std::string& m) { throw std::runtime_error(m); }

// ---------- zip(저장 방식, zip64 포함) ----------
struct ZipEntry { uint64_t off, size; uint16_t method; };
struct Zip {
  const uint8_t* p = nullptr;
  size_t n = 0;
  std::map<std::string, ZipEntry> files;
  static uint16_t u16(const uint8_t* q) { return q[0] | q[1] << 8; }
  static uint32_t u32(const uint8_t* q) { return u16(q) | (uint32_t)u16(q + 2) << 16; }
  static uint64_t u64(const uint8_t* q) { return u32(q) | (uint64_t)u32(q + 4) << 32; }
  void open(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("열 수 없음: " + path);
    struct stat st;
    fstat(fd, &st);
    n = st.st_size;
    p = (const uint8_t*)mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) die("mmap 실패");
    // 끝 디렉터리
    int64_t e = -1;
    for (int64_t i = (int64_t)n - 22; i >= 0 && i >= (int64_t)n - 65557; i--)
      if (u32(p + i) == 0x06054b50) { e = i; break; }
    if (e < 0) die("zip 끝 디렉터리 없음");
    uint64_t cd_off = u32(p + e + 16), cd_n = u16(p + e + 10);
    if (cd_off == 0xffffffffu || cd_n == 0xffff) {  // zip64
      int64_t loc = e - 20;
      if (loc < 0 || u32(p + loc) != 0x07064b50) die("zip64 위치 없음");
      uint64_t z64 = u64(p + loc + 8);
      if (u32(p + z64) != 0x06064b50) die("zip64 끝 디렉터리 없음");
      cd_n = u64(p + z64 + 32);
      cd_off = u64(p + z64 + 48);
    }
    const uint8_t* q = p + cd_off;
    for (uint64_t k = 0; k < cd_n; k++) {
      if (u32(q) != 0x02014b50) die("zip 중앙 디렉터리 깨짐");
      uint16_t method = u16(q + 10);
      uint64_t csize = u32(q + 20), usize = u32(q + 24), loff = u32(q + 42);
      uint16_t nl = u16(q + 28), xl = u16(q + 30), cl = u16(q + 32);
      std::string name((const char*)q + 46, nl);
      const uint8_t* x = q + 46 + nl;
      for (const uint8_t* xe = x + xl; x + 4 <= xe;) {
        uint16_t id = u16(x), sz = u16(x + 2);
        if (id == 0x0001) {
          const uint8_t* y = x + 4;
          if (usize == 0xffffffffu) usize = u64(y), y += 8;
          if (csize == 0xffffffffu) csize = u64(y), y += 8;
          if (loff == 0xffffffffu) loff = u64(y), y += 8;
        }
        x += 4 + sz;
      }
      const uint8_t* lh = p + loff;
      if (u32(lh) != 0x04034b50) die("zip 지역 머리 깨짐: " + name);
      uint64_t data = loff + 30 + u16(lh + 26) + u16(lh + 28);
      files[name] = {data, usize, method};
      q += 46 + nl + xl + cl;
    }
  }
  const ZipEntry& find_suffix(const std::string& suf, std::string* full = nullptr) const {
    for (auto& [k, v] : files)
      if (k.size() >= suf.size() && k.compare(k.size() - suf.size(), suf.size(), suf) == 0) {
        if (full) *full = k;
        return v;
      }
    die("zip 안에 없음: " + suf);
  }
};

// ---------- pickle(허용 목록) ----------
struct Obj;
using P = std::shared_ptr<Obj>;
struct Obj {
  enum T { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Storage, Tensor, Mark } t = None;
  int64_t i = 0;
  double f = 0;
  std::string s;                 // Str · Global("mod.name") · Storage 키
  std::vector<P> items;          // Tuple · List
  std::vector<std::pair<P, P>> dict;
  // Storage: s = 키, dtype 이름(st_type)
  std::string st_type;
  // Tensor
  P storage;
  int64_t offset = 0;
  std::vector<int64_t> size, stride;
};
P mk(Obj::T t) { auto o = std::make_shared<Obj>(); o->t = t; return o; }

struct Unpickler {
  const uint8_t* p; size_t n, pos = 0;
  std::vector<P> stack;
  std::map<int64_t, P> memo;
  uint8_t u8() { if (pos >= n) die("pickle 끝"); return p[pos++]; }
  uint32_t u32() { uint32_t v; memcpy(&v, p + pos, 4); pos += 4; return v; }
  uint16_t u16() { uint16_t v; memcpy(&v, p + pos, 2); pos += 2; return v; }
  std::string line() { size_t s = pos; while (p[pos] != '\n') pos++; return std::string((const char*)p + s, pos++ - s); }
  std::string bytes(size_t k) { std::string r((const char*)p + pos, k); pos += k; return r; }
  std::vector<P> pop_mark() {
    std::vector<P> r;
    while (!stack.empty() && stack.back()->t != Obj::Mark) r.insert(r.begin(), stack.back()), stack.pop_back();
    if (stack.empty()) die("MARK 없음");
    stack.pop_back();
    return r;
  }
  P pop() { if (stack.empty()) die("스택 빔"); P x = stack.back(); stack.pop_back(); return x; }
  static int64_t as_int(const P& o) { if (o->t != Obj::Int && o->t != Obj::Bool) die("정수 아님"); return o->i; }
  P reduce(P fn, P args) {
    if (fn->t != Obj::Global) die("REDUCE 대상이 전역 아님");
    if (fn->s == "collections.OrderedDict") return mk(Obj::Dict);
    if (fn->s == "torch._utils._rebuild_tensor_v2" || fn->s == "torch._utils._rebuild_tensor") {
      auto& a = args->items;
      if (a.size() < 4 || a[0]->t != Obj::Storage) die("_rebuild_tensor 인자");
      P t = mk(Obj::Tensor);
      t->storage = a[0];
      t->offset = as_int(a[1]);
      for (auto& x : a[2]->items) t->size.push_back(as_int(x));
      for (auto& x : a[3]->items) t->stride.push_back(as_int(x));
      return t;
    }
    if (fn->s == "torch._utils._rebuild_parameter") {  // (data, requires_grad, hooks)
      return args->items.at(0);
    }
    die("허용하지 않은 전역 호출: " + fn->s);
  }
  P run() {
    for (;;) {
      uint8_t op = u8();
      switch (op) {
        case 0x80: u8(); break;                          // PROTO
        case 0x95: pos += 8; break;                       // FRAME
        case '}': stack.push_back(mk(Obj::Dict)); break;  // EMPTY_DICT
        case ']': stack.push_back(mk(Obj::List)); break;
        case ')': stack.push_back(mk(Obj::Tuple)); break;
        case '(': stack.push_back(mk(Obj::Mark)); break;
        case 'N': stack.push_back(mk(Obj::None)); break;
        case 0x88: { P o = mk(Obj::Bool); o->i = 1; stack.push_back(o); break; }
        case 0x89: { P o = mk(Obj::Bool); o->i = 0; stack.push_back(o); break; }
        case 'K': { P o = mk(Obj::Int); o->i = u8(); stack.push_back(o); break; }
        case 'M': { P o = mk(Obj::Int); o->i = u16(); stack.push_back(o); break; }
        case 'J': { P o = mk(Obj::Int); o->i = (int32_t)u32(); stack.push_back(o); break; }
        case 0x8a: {  // LONG1
          int k = u8(); int64_t v = 0;
          for (int j = 0; j < k; j++) v |= (int64_t)p[pos + j] << (8 * j);
          if (k > 0 && k < 8 && (p[pos + k - 1] & 0x80)) v -= (int64_t)1 << (8 * k);
          pos += k;
          P o = mk(Obj::Int); o->i = v; stack.push_back(o); break;
        }
        case 'G': { uint64_t b = 0; for (int j = 0; j < 8; j++) b = b << 8 | p[pos + j]; pos += 8; double d; memcpy(&d, &b, 8); P o = mk(Obj::Float); o->f = d; stack.push_back(o); break; }
        case 'X': { uint32_t k = u32(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }
        case 0x8c: { uint32_t k = u8(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }
        case 'U': { uint32_t k = u8(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }  // SHORT_BINSTRING
        case 'T': { uint32_t k = u32(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }
        case 'C': { uint32_t k = u8(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }  // SHORT_BINBYTES
        case 'B': { uint32_t k = u32(); P o = mk(Obj::Str); o->s = bytes(k); stack.push_back(o); break; }
        case 'c': { std::string m = line(), nm = line(); P o = mk(Obj::Global); o->s = m + "." + nm; stack.push_back(o); break; }
        case 0x93: { P nm = pop(), m = pop(); P o = mk(Obj::Global); o->s = m->s + "." + nm->s; stack.push_back(o); break; }  // STACK_GLOBAL
        case 'q': memo[u8()] = stack.back(); break;
        case 'r': memo[u32()] = stack.back(); break;
        case 0x94: memo[(int64_t)memo.size()] = stack.back(); break;  // MEMOIZE
        case 'h': stack.push_back(memo.at(u8())); break;
        case 'j': stack.push_back(memo.at(u32())); break;
        case 't': { P o = mk(Obj::Tuple); o->items = pop_mark(); stack.push_back(o); break; }
        case 0x85: { P o = mk(Obj::Tuple); o->items = {pop()}; stack.push_back(o); break; }
        case 0x86: { P b = pop(), a = pop(); P o = mk(Obj::Tuple); o->items = {a, b}; stack.push_back(o); break; }
        case 0x87: { P c = pop(), b = pop(), a = pop(); P o = mk(Obj::Tuple); o->items = {a, b, c}; stack.push_back(o); break; }
        case 'a': { P x = pop(); stack.back()->items.push_back(x); break; }
        case 'e': { auto xs = pop_mark(); for (auto& x : xs) stack.back()->items.push_back(x); break; }
        case 's': { P v = pop(), k = pop(); stack.back()->dict.push_back({k, v}); break; }
        case 'u': { auto xs = pop_mark(); for (size_t j = 0; j + 1 < xs.size(); j += 2) stack.back()->dict.push_back({xs[j], xs[j + 1]}); break; }
        case 'R': { P args = pop(), fn = pop(); stack.push_back(reduce(fn, args)); break; }
        case 0x81: { P args = pop(), cls = pop(); stack.push_back(reduce(cls, args)); break; }  // NEWOBJ
        case 'b': { P state = pop(); (void)state; break; }  // BUILD: OrderedDict 상태 등은 버림
        case 'Q': {  // BINPERSID: ('storage', 타입, 키, 장치, 개수)
          P pid = pop();
          if (pid->t != Obj::Tuple || pid->items.size() < 5) die("persistent id 모양");
          P o = mk(Obj::Storage);
          o->st_type = pid->items[1]->s;  // 전역(torch.FloatStorage) 또는 문자열
          o->s = pid->items[2]->s;
          stack.push_back(o);
          break;
        }
        case '.': return pop();
        default: { char b[64]; snprintf(b, sizeof b, "모르는 pickle 명령 0x%02x @%zu", op, pos - 1); die(b); }
      }
    }
  }
};

struct Out { std::string name, dtype; std::vector<int64_t> shape; const uint8_t* src; int64_t esz; std::vector<int64_t> stride; int64_t offset; };

void flatten(const P& o, const std::string& prefix, std::vector<std::pair<std::string, P>>& out) {
  if (o->t == Obj::Dict) {
    for (auto& [k, v] : o->dict) {
      std::string key = k->t == Obj::Str ? k->s : std::to_string(k->i);
      flatten(v, prefix.empty() ? key : prefix + "." + key, out);
    }
  } else if (o->t == Obj::Tensor) {
    out.push_back({prefix, o});
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "쓰기: %s <in.ckpt> <out.safetensors> [접두사]\n", argv[0]);
    return 2;
  }
  try {
    Zip z;
    z.open(argv[1]);
    std::string pkl_name;
    const ZipEntry& pk = z.find_suffix("/data.pkl", &pkl_name);
    if (pk.method != 0) die("data.pkl 이 압축됨");
    std::string root = pkl_name.substr(0, pkl_name.size() - strlen("data.pkl"));
    Unpickler u{z.p + pk.off, pk.size};
    P top = u.run();
    std::vector<std::pair<std::string, P>> ts;
    flatten(top, "", ts);
    std::string filt = argc > 3 ? argv[3] : "";
    std::vector<Out> outs;
    for (auto& [name, t] : ts) {
      std::string nm = name;
      if (!filt.empty()) {
        if (nm.compare(0, filt.size(), filt) != 0) continue;
        nm = nm.substr(filt.size());
      }
      std::string ty = t->storage->st_type;
      if (ty.rfind("torch.", 0) == 0) ty = ty.substr(6);
      std::string dt;
      int64_t esz;
      if (ty == "FloatStorage") dt = "F32", esz = 4;
      else if (ty == "HalfStorage") dt = "F16", esz = 2;
      else if (ty == "BFloat16Storage") dt = "BF16", esz = 2;
      else if (ty == "LongStorage") dt = "I64", esz = 8;
      else if (ty == "IntStorage") dt = "I32", esz = 4;
      else if (ty == "BoolStorage") dt = "BOOL", esz = 1;
      else if (ty == "ByteStorage") dt = "U8", esz = 1;
      else die("모르는 저장 형: " + ty + " (" + name + ")");
      const ZipEntry& e = z.files.at(root + "data/" + t->storage->s);
      if (e.method != 0) die("저장 자료가 압축됨");
      outs.push_back({nm, dt, t->size, z.p + e.off, esz, t->stride, t->offset});
    }
    // 머리
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < outs.size(); i++) {
      auto& o = outs[i];
      int64_t numel = 1;
      for (auto d : o.shape) numel *= d;
      uint64_t bytes = numel * o.esz;
      hdr += (i ? "," : "") + std::string("\"") + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[";
      for (size_t k = 0; k < o.shape.size(); k++) hdr += (k ? "," : "") + std::to_string(o.shape[k]);
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
      off += bytes;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    FILE* f = fopen(argv[2], "wb");
    if (!f) die(std::string("쓸 수 없음: ") + argv[2]);
    uint64_t hl = hdr.size();
    fwrite(&hl, 8, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    std::vector<uint8_t> buf;
    for (auto& o : outs) {
      int64_t numel = 1;
      for (auto d : o.shape) numel *= d;
      // 연속인지
      bool contig = true;
      int64_t expect = 1;
      for (int k = (int)o.shape.size() - 1; k >= 0; k--) {
        if (o.shape[k] != 1 && o.stride[k] != expect) contig = false;
        expect *= o.shape[k];
      }
      const uint8_t* base = o.src + o.offset * o.esz;
      if (contig) {
        fwrite(base, o.esz, numel, f);
      } else {
        buf.resize(numel * o.esz);
        std::vector<int64_t> idx(o.shape.size(), 0);
        for (int64_t j = 0; j < numel; j++) {
          int64_t so = 0;
          for (size_t k = 0; k < idx.size(); k++) so += idx[k] * o.stride[k];
          memcpy(&buf[j * o.esz], base + so * o.esz, o.esz);
          for (int k = (int)idx.size() - 1; k >= 0; k--) {
            if (++idx[k] < o.shape[k]) break;
            idx[k] = 0;
          }
        }
        fwrite(buf.data(), 1, buf.size(), f);
      }
    }
    fclose(f);
    printf("%zu 텐서, %.1f MB → %s\n", outs.size(), off / 1e6, argv[2]);
  } catch (const std::exception& e) {
    fprintf(stderr, "실패: %s\n", e.what());
    return 1;
  }
  return 0;
}
