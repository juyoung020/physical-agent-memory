#!/usr/bin/env bash
# 실시간 서버(8092 실시간 + 8093 재생 데모, 한 프로세스) 감시: 끝나면(장치 문맥 오류 = 종료 75 포함) 5 초 뒤 다시 띄움.
# 끄기: tools/serve.sh stop (PID 파일 data/serve.pid 의 감시자와 서버를 끔)
set -uo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = stop ]; then
  [ -f data/serve.pid ] && kill "$(cat data/serve.pid)" 2>/dev/null
  [ -f data/live.pid ] && kill "$(cat data/live.pid)" 2>/dev/null
  exit 0
fi
echo $$ > data/serve.pid
export PAM_DA3FILE=${PAM_DA3FILE:-$PWD/data/da3mv/L_k8_umeyama.dl}
while true; do
  target/release/pam run --live --depth da3mv --mem "$PWD/memory_store/desk" --serve 100.127.251.5:8092 \
    --and --depth da3file --realtime --repeat 50 --hold \
    --replay ~/skillarm/vla/data/real_demo/eraser_1123 --eps 36-43 --replay ~/skillarm/vla/runs/real/eraser_b_exec1 \
    --mem "$PWD/data/demo_mem" --serve 100.127.251.5:8093 >> data/servers.log 2>&1 &
  echo $! > data/live.pid
  cp data/live.pid data/demo.pid
  wait $!
  echo "$(date '+%F %T') 서버 끝남(코드 $?), 5 초 뒤 다시" >> data/servers.log
  sleep 5
done
