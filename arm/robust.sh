#!/usr/bin/env bash
# 집기 흔들기 관문: 과제마다 pam-arm drive 의 draft 로 프로그램을 짓고, 대상 물체를 ±10 mm(x, y) · ±10°(세로축) 옮긴
# 사본 6 개에서 같은 프로그램을 돌려(draft 답의 robust) 몇 개가 되는지 표 한 장으로 낸다. 실물 팔은 기억의 가운데 오차(1–2 cm)를 안고 움직이므로
# 흔들기를 못 견디는 프로그램은 실물에서 빗나간다.
# 쓰는 법(저장소 뿌리에서):  arm/robust.sh
#   BIN=<pam-arm 이 있는 폴더>(기본 target/release) · PORT=<drive 세션 포트>(기본 18595)
#   MEM=<기억 폴더> MEM_SCENE=<장면> MEM_TASK="<O 번호> <x,y>": 기억 물체 과제 한 줄을 더한다(예: pour 장면을 모델 깊이로 훑은 기억의 흰 머그)
# 결과: 화면 표와 data/robust/<시각>.tsv. draft 가 안 되거나 흔들기 사본이 하나라도 실패한 줄이 있으면 끝 코드 1.
set -u
BIN=${BIN:-target/release}
PORT=${PORT:-18595}
mkdir -p data/robust
OUT=data/robust/$(date +%Y%m%d_%H%M%S).tsv
bad=0

# 장면 · 대상 · 놓을 자리(x,y mm) 또는 pour:<받는 그릇>
TASKS=(
  "pick 0 190,-70"
  "pick 3 -240,50"
  "pick_cup 3 -320,0"
  "center 6 170,-20"
  "pour 0 pour:1"
)

run_task() { # 장면 · 대상 · 놓을 자리 · 기억 폴더(없으면 빈 것)
  local scene=$1 target=$2 place=$3 mem=$4
  local args=(drive "arm/scenes/$scene.txt" --port "$PORT")
  [ -n "$mem" ] && args+=(--memory "$mem")
  "$BIN/pam-arm" "${args[@]}" >/dev/null 2>&1 &
  local pid=$!
  for _ in $(seq 60); do "$BIN/pam-arm" drive-send "$PORT" '{"cmd":"info"}' >/dev/null 2>&1 && break; sleep 1; done
  local tj
  case "$target" in O*) tj="\"$target\"" ;; *) tj=$target ;; esac
  local req
  case "$place" in
    pour:*) local into=${place#pour:}; case "$into" in O*) into="\"$into\"" ;; esac; req="{\"cmd\":\"draft\",\"target\":$tj,\"pour_into\":$into}" ;;
    *) req="{\"cmd\":\"draft\",\"target\":$tj,\"place_mm\":[$place]}" ;;
  esac
  local ans
  ans=$("$BIN/pam-arm" drive-send "$PORT" "$req" 2>&1)
  "$BIN/pam-arm" drive-send "$PORT" '{"cmd":"quit"}' >/dev/null 2>&1
  wait "$pid" 2>/dev/null
  local verdict passed of
  verdict=$(printf '%s' "$ans" | sed -n 's/.*"verdict":"\([^"]*\)".*/\1/p' | head -c 110)
  [ -z "$verdict" ] && verdict=$(printf '%s' "$ans" | sed -n 's/.*"error":"\([^"]*\)".*/\1/p' | head -c 110)
  passed=$(printf '%s' "$ans" | sed -n 's/.*"passed":\([0-9]*\).*/\1/p')
  of=$(printf '%s' "$ans" | sed -n 's/.*"robust":{[^}]*"of":\([0-9]*\).*/\1/p')
  [ -z "$of" ] && of=$(printf '%s' "$ans" | sed -n 's/.*"of":\([0-9]*\).*/\1/p')
  printf '%s\t%s\t%s\t%s/%s\t%s\n' "$scene" "$target" "$place" "${passed:-0}" "${of:-6}" "$verdict" | tee -a "$OUT"
  case "$verdict" in OK*) [ "${passed:-0}" = "${of:-6}" ] || bad=1 ;; *) bad=1 ;; esac
}

printf 'scene\ttarget\tplace\tjitter_ok\tdraft verdict\n' | tee "$OUT"
for t in "${TASKS[@]}"; do
  # shellcheck disable=SC2086
  run_task $t ""
done
if [ -n "${MEM:-}" ]; then
  # shellcheck disable=SC2086
  run_task "${MEM_SCENE:-pour}" ${MEM_TASK:-O10 180,40} "$MEM"
fi
echo "결과: $OUT"
exit $bad
