#!/usr/bin/env bash
# 지도 · 물체 회귀 관문: 장면마다 pam-arm scan(정답 깊이 + 모델 깊이) → check · quality 결과를 표 한 장으로.
# 쓰는 법(저장소 뿌리에서):  arm/gate.sh [장면 ...]   (기본 desk ring mix1 mix2 still desk_calib clutter gaps)
#   BIN=<pam-arm · ondevice 가 있는 폴더>(기본 target/release) · PORTS=<모델,정답 뷰어 포트>(기본 18492,18493: 실시간 8092 · 8093 과 겹치지 않게)
#   TAG=<이름>(기본 <시각>_<pid>): 이 실행의 스캔 이름 gate_<장면>_<TAG>. 스트림 data/sim/gate_<장면>_<TAG>/*.mmf · 기억 data/memory/gate_<장면>_<TAG>_{gt,model}
#   은 이 실행만의 것이라 다른 실행과 겹치지 않는다.
#   KEEP=1 이면 스트림(장면당 0.4–1 GB)을 남긴다. 기본은 잰 뒤 이 실행이 만든 스트림만 지운다.
# 결과: data/gate/<시각>.tsv(한 줄 = 장면 · 깊이) 와 화면 표.
# 판정: 기준선 BASE(기본 arm/gate_baseline.tsv = docs/gate.md "Baseline" 표)와 장면 · 깊이마다 docs/gate.md
#   "Pass rule" 대로 견준다. 스캔이 실패하거나, 기준선에 없거나, 한 줄이라도 규칙을 어기면 그 줄을 찍고 끝 코드 1.
set -u
BIN=${BIN:-target/release}
PORTS=${PORTS:-18492,18493}
SCENES=${*:-desk ring mix1 mix2 still desk_calib clutter gaps}
BASE=${BASE:-arm/gate_baseline.tsv}
bad=0
TAG=${TAG:-$(date +%Y%m%d_%H%M%S)_$$}
mkdir -p data/gate
OUT=data/gate/$(date +%Y%m%d_%H%M%S).tsv

# 이름 맞음: 정답 물체 → 받아 주는 이름(정규식, vocab/indoor.txt 에 있는 가까운 낱말 포함)
accept() {
  case "$1" in
    *Mug*) echo 'cup|mug' ;;
    *Cereal_Bowl*) echo 'bowl' ;;
    *Cereal*box*|*Cereal_Honey*) echo 'box|cereal' ;;
    *Triceratops*) echo 'toy|dinosaur|figurine' ;;
    *Mouse*) echo 'mouse' ;;
    *Tape*) echo 'tape' ;;
    *Pencil_Case*) echo 'case|pouch|bag|pencil|wallet' ;;
    *Crayons*) echo 'crayon|box|pencil' ;;
    BABY_CAR) echo 'toy|car' ;;
    *Toaster*) echo 'toaster|appliance' ;;
    *Fry_Pan*) echo 'pan|skillet|wok' ;;
    *Flower_Pot*) echo 'pot|vase|planter|plant' ;;
    *Backpack*) echo 'backpack|bag' ;;
    *Teapot*) echo 'teapot|kettle|pitcher|jug' ;;
    *Shoe*) echo 'shoe|sneaker|boot' ;;
    *Basket*) echo 'basket' ;;
    *) echo '^$' ;;
  esac
}

# json 에서 키의 n 번째 수(serde_json 은 키를 abc 순으로 써서 quality.json 의 첫 블록이 "all")
num() { grep -o "\"$2\": *[-0-9][-0-9.eE+]*" "$1" | sed -n "${3:-1}p" | sed 's/.*: *//'; }

# check.json → "맞은 이름 수/찾은 수 · 놓친 정답 이름들"
names() {
  awk -F'"' '/"objects":/ {n=""} /"name":/ {n=$4} /"truth": "/ {print $4 "\t" (n==""?"-":n); n=""}' "$1" | {
    ok=0; found=0; missed=""
    while IFS=$'\t' read -r t n; do
      if [ "$n" = "-" ]; then missed="$missed ${t:0:12}"; continue; fi
      found=$((found+1))
      echo "$n" | grep -Eiq "$(accept "$t")" && ok=$((ok+1))
    done
    echo "$ok/$found|${missed# }"
  }
}

printf 'scene\tdepth\tfound\textra\txy_mm\tz_mm\tnames_ok\tacc_med_mm\tcomp_2cm\tF_2cm\tmap_pts\tmissed\n' > "$OUT"
for s in $SCENES; do
  n=gate_${s}_$TAG
  echo "== $s" >&2
  "$BIN/pam-arm" scan "arm/scenes/$s.txt" --name "$n" --ports "$PORTS" --exit > "data/gate/$n.log" 2>&1 || { echo "scan 실패: $s (data/gate/$n.log)" >&2; printf '%s\t-\tFAIL\n' "$s" >> "$OUT"; bad=1; continue; }
  for d in gt model; do
    m=data/memory/${n}_$d
    c=$m/check.json; q=$m/quality/quality.json
    [ -f "$c" ] && [ -f "$q" ] || { printf '%s\t%s\tFAIL\n' "$s" "$d" >> "$OUT"; continue; }
    nm=$(names "$c")
    printf '%s\t%s\t%s/%s\t%s\t%.0f\t%.0f\t%s\t%.1f\t%.3f\t%.3f\t%s\t%s\n' "$s" "$d" \
      "$(num "$c" found)" "$(num "$c" truth)" "$(num "$c" extra)" "$(num "$c" mean_xy_err_mm)" "$(num "$c" mean_abs_z_err_mm)" \
      "${nm%%|*}" "$(num "$q" median_mm 1)" "$(num "$q" within_2cm 2)" "$(num "$q" f_2cm 1)" "$(num "$q" map_points 1)" "${nm#*|}" >> "$OUT"
  done
  [ "${KEEP:-0}" = 1 ] || rm -f "data/sim/$n/gt.mmf" "data/sim/$n/model.mmf"
done
column -t -s $'\t' "$OUT"
echo "표: $OUT · 기억 data/memory/gate_<장면>_${TAG}_{gt,model}" >&2

# 기준선과 견주기: 나빠진 줄마다 한 줄, 하나라도 있으면 끝 코드 1
awk -F'\t' 'NR == FNR { if (FNR > 1) b[$1 " " $2] = $0; next }
  FNR == 1 { next }
  { k = $1 " " $2
    if ($3 == "FAIL") { print "FAIL " k; bad = 1; next }
    if (!(k in b)) { print "NO BASELINE " k ": nothing to compare it with"; bad = 1; next }
    split(b[k], B, "\t"); split($3, f, "/"); split(B[3], bf, "/"); split($7, n, "/"); split(B[7], bn, "/")
    r = ""
    if (f[1] < bf[1]) r = r " found " f[1] "<" bf[1]
    if ($4 > B[4]) r = r " extra " $4 ">" B[4]
    if (n[1] < bn[1] - 1) r = r " names " n[1] "<" bn[1] "-1"
    if ($5 > B[5] + 3) r = r " xy " $5 ">" B[5] "+3"
    if ($6 > B[6] + 3) r = r " z " $6 ">" B[6] "+3"
    if ($8 > B[8] + 0.2) r = r " acc " $8 ">" B[8] "+0.2"
    if ($9 < B[9] - 0.005) r = r " comp " $9 "<" B[9] "-0.005"
    if ($10 < B[10] - 0.005) r = r " F " $10 "<" B[10] "-0.005"
    if (r != "") { print "REGRESSED " k ":" r; bad = 1 } }
  END { exit bad }' "$BASE" "$OUT" >&2 || bad=1
[ "$bad" = 0 ] && echo "관문 통과" >&2 || echo "관문 실패" >&2
exit "$bad"
