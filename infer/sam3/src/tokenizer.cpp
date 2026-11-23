#include "tokenizer.hpp"

#include <cctype>
#include <climits>
#include <cstring>
#include <fstream>
#include <sstream>

#include "common.hpp"

namespace sam3 {

static std::string utf8(int cp) {
  std::string s;
  if (cp < 0x80) {
    s += char(cp);
  } else if (cp < 0x800) {
    s += char(0xC0 | (cp >> 6));
    s += char(0x80 | (cp & 0x3F));
  } else {
    s += char(0xE0 | (cp >> 12));
    s += char(0x80 | ((cp >> 6) & 0x3F));
    s += char(0x80 | (cp & 0x3F));
  }
  return s;
}

Tokenizer::Tokenizer(const std::string& dir) {
  // GPT-2 바이트 → 유니코드 표
  std::vector<int> bs;
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<bool> has(256, false);
  for (int b : bs) has[b] = true;
  int n = 0;
  for (int b = 0; b < 256; ++b) byte_enc_[b] = has[b] ? utf8(b) : utf8(256 + n++);

  // vocab.json: {"tok": id, ...} (\uXXXX · \" · \\ 풀기)
  std::ifstream fv(dir + "/vocab.json");
  S3_CHECK(fv, "open %s/vocab.json", dir.c_str());
  std::stringstream ss;
  ss << fv.rdbuf();
  const std::string js = ss.str();
  size_t i = 0;
  while ((i = js.find('"', i)) != std::string::npos) {
    std::string key;
    ++i;
    while (js[i] != '"') {
      if (js[i] == '\\') {
        ++i;
        if (js[i] == 'u') {
          key += utf8(std::stoi(js.substr(i + 1, 4), nullptr, 16));
          i += 5;
          continue;
        }
        key += js[i] == 'n' ? '\n' : js[i] == 't' ? '\t' : js[i];
        ++i;
        continue;
      }
      key += js[i++];
    }
    ++i;
    const size_t c = js.find(':', i);
    size_t e = c + 1;
    while (js[e] == ' ') ++e;
    size_t f = e;
    while (js[f] >= '0' && js[f] <= '9') ++f;
    vocab_[key] = std::stoi(js.substr(e, f - e));
    i = f;
  }
  std::ifstream fm(dir + "/merges.txt");
  S3_CHECK(fm, "open %s/merges.txt", dir.c_str());
  std::string line;
  int r = 0;
  while (std::getline(fm, line)) {
    if (line.empty() || line[0] == '#') continue;
    const size_t sp = line.find(' ');
    rank_[{line.substr(0, sp), line.substr(sp + 1)}] = r++;
  }
}

// UTF-8 글자 단위로 자름
static std::vector<std::string> chars(const std::string& s) {
  std::vector<std::string> o;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = s[i];
    const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    o.push_back(s.substr(i, n));
    i += n;
  }
  return o;
}

std::vector<std::string> Tokenizer::bpe(const std::string& word) const {
  std::vector<std::string> w = chars(word);
  if (w.empty()) return w;
  w.back() += "</w>";
  while (w.size() > 1) {
    int best = INT_MAX;
    size_t bi = 0;
    for (size_t k = 0; k + 1 < w.size(); ++k) {
      auto it = rank_.find({w[k], w[k + 1]});
      if (it != rank_.end() && it->second < best) best = it->second, bi = k;
    }
    if (best == INT_MAX) break;
    const std::string a = w[bi], b = w[bi + 1];
    std::vector<std::string> nw;
    for (size_t k = 0; k < w.size();) {
      if (k + 1 < w.size() && w[k] == a && w[k + 1] == b) {
        nw.push_back(a + b);
        k += 2;
      } else {
        nw.push_back(w[k++]);
      }
    }
    w.swap(nw);
  }
  return w;
}

int Tokenizer::encode(const std::string& text, int* ids) const {
  // 공백 정리 + 소문자
  std::string t;
  bool sp = true;
  for (unsigned char c : text) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      if (!sp) t += ' ';
      sp = true;
    } else {
      t += char(c < 0x80 ? tolower(c) : c);
      sp = false;
    }
  }
  while (!t.empty() && t.back() == ' ') t.pop_back();
  // CLIP 정규식 근사: 's 't 're 've 'm 'll 'd | 글자들 | 숫자 하나 | 기호들
  std::vector<std::string> words;
  auto is_letter = [](unsigned char c) { return isalpha(c) || c >= 0x80; };
  for (size_t i = 0; i < t.size();) {
    const unsigned char c = t[i];
    if (c == ' ') {
      ++i;
      continue;
    }
    if (c == '\'') {
      static const char* cs[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
      bool hit = false;
      for (const char* x : cs) {
        const size_t L = strlen(x);
        if (t.compare(i, L, x) == 0) {
          words.push_back(x);
          i += L;
          hit = true;
          break;
        }
      }
      if (hit) continue;
    }
    size_t j = i;
    if (is_letter(c)) {
      while (j < t.size() && is_letter(t[j])) ++j;
    } else if (isdigit(c)) {
      j = i + 1;
    } else {
      while (j < t.size() && t[j] != ' ' && !is_letter(t[j]) && !isdigit(static_cast<unsigned char>(t[j]))) ++j;
    }
    words.push_back(t.substr(i, j - i));
    i = j;
  }
  int n = 0;
  ids[n++] = kBos;
  for (auto& w : words) {
    std::string enc;
    for (unsigned char c : w) enc += byte_enc_[c];
    for (auto& piece : bpe(enc)) {
      auto it = vocab_.find(piece);
      if (it != vocab_.end() && n < kLen - 1) ids[n++] = it->second;
    }
  }
  ids[n++] = kEos;
  for (int k = n; k < kLen; ++k) ids[k] = kEos;
  return n;
}

}  // namespace sam3
