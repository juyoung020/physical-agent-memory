#!/usr/bin/env bash
# 지도 · 물체 회귀 관문: 장면마다 pam-arm scan(정답 깊이 + 모델 깊이) → check · quality 결과를 표 한 장으로.
# 쓰는 법(저장소 뿌리에서):  ONDEVICE_MODELS=C:/ondevice/models arm/gate.sh [장면 ...]   (기본 desk ring mix1 mix2)
#   BIN=<pam-arm · ondevice 가 있는 폴더>(기본 target/release) · PORTS=<모델,정답 뷰어 포트>(기본 18492,18493: 실시간 8092 · 8093 과 겹치지 않게)
#   KEEP=1 이면 스트림(data/sim/gate_<장면>/*.mmf, 장면당 0.4–1 GB)을 남긴다. 기본은 잰 뒤 지운다.
# 결과: data/gate/<시각>.tsv(한 줄 = 장면 · 깊이) 와 화면 표. 판정은 docs/map_audit.md "Regression gate" 의 기준선과 견준다.
set -u
BIN=${BIN:-target/release}
PORTS=${PORTS:-18492,18493}
SCENES=${*:-desk ring mix1 mix2}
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
  n=gate_$s
  echo "== $s" >&2
  "$BIN/pam-arm" scan "arm/scenes/$s.txt" --name "$n" --ports "$PORTS" --exit > "data/gate/$n.log" 2>&1 || { echo "scan 실패: $s (data/gate/$n.log)" >&2; continue; }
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
echo "표: $OUT" >&2
