// PAM 질의 클라이언트(헤더 하나, POSIX 소켓, 외부 라이브러리 없음).
// skillarm 하네스(ApiImpl::recall_object)와 VLA 실행기가 같은 PC 의 pam 서버에 묻는다.
//
//   skillarm_memory::Client c("127.0.0.1", 8092);
//   std::string json = c.get("/api/query?k=3&q=" + skillarm_memory::url("지우개"));   // 후보 JSON
//   std::string md   = c.get("/api/brief?budget=300");                                 // LLM 용 요약
//
// 답 형식은 docs/api.md. JSON 풀기는 부르는 쪽(skillarm 은 이미 쓰는 JSON 파서)이 한다.
#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace skillarm_memory {

inline std::string url(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += char(c);
    else { char b[4]; std::snprintf(b, sizeof b, "%%%02X", c); o += b; }
  }
  return o;
}

class Client {
 public:
  Client(std::string host, int port, int timeout_ms = 500) : host_(std::move(host)), port_(port), timeout_ms_(timeout_ms) {}
  // GET path → 본문. 실패하면 std::runtime_error
  std::string get(const std::string& path) const {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket");
    timeval tv{timeout_ms_ / 1000, (timeout_ms_ % 1000) * 1000};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port_);
    ::inet_pton(AF_INET, host_.c_str(), &a.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) { ::close(fd); throw std::runtime_error("PAM not reachable"); }
    std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host_ + "\r\nConnection: close\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string r;
    char buf[8192];
    for (ssize_t n; (n = ::recv(fd, buf, sizeof buf, 0)) > 0;) r.append(buf, size_t(n));
    ::close(fd);
    auto p = r.find("\r\n\r\n");
    if (r.compare(0, 12, "HTTP/1.1 200") != 0 || p == std::string::npos) throw std::runtime_error("PAM: bad reply");
    return r.substr(p + 4);
  }

 private:
  std::string host_;
  int port_, timeout_ms_;
};

}  // namespace skillarm_memory
