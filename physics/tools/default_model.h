// 도구들의 기본 모델 경로: 저장소의 kin/so101/real_desk.xml(이 파일 자리 physics/tools/ 에서 두 단계 위). 팔 메쉬는 `pam-arm models fetch` 가 받는다
#pragma once
#include <filesystem>
#include <string>

inline std::string pp_default_xml() {
  return (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "kin" / "so101" / "real_desk.xml").string();
}
