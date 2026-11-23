// CLIP BPE 토큰화(vocab.json + merges.txt): 소문자 · 공백 정리 · 바이트→유니코드 · BPE, <|startoftext|> … <|endoftext|>, 32 로 채움
#pragma once
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace sam3 {

class Tokenizer {
 public:
  static constexpr int kLen = 32, kBos = 49406, kEos = 49407;
  explicit Tokenizer(const std::string& dir);
  // ids[32](패딩 = eos), 돌려주는 값 = 유효 길이(bos..eos)
  int encode(const std::string& text, int* ids) const;

 private:
  std::vector<std::string> bpe(const std::string& word) const;
  std::unordered_map<std::string, int> vocab_;
  std::map<std::pair<std::string, std::string>, int> rank_;
  std::string byte_enc_[256];
};

}  // namespace sam3
