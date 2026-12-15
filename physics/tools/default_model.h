// 도구들의 기본 모델 경로: 홈 폴더(리눅스 HOME, 윈도우 USERPROFILE)의 skillarm/models/so101/real_desk.xml
#pragma once
#include <cstdlib>
#include <string>

inline std::string pp_default_xml() {
  const char* h = std::getenv("HOME");
  if (!h || !*h) h = std::getenv("USERPROFILE");
  return std::string(h ? h : ".") + "/skillarm/models/so101/real_desk.xml";
}
