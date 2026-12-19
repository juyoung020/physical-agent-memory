#!/usr/bin/env bash
# 물체 기억 벤치(관문과 따로): 장면마다 pam-arm scan(정답 깊이 + 모델 깊이) → pam-arm bench 로 정답 물체와 견준 표 한 장.
# 쓰는 법(저장소 뿌리에서):  arm/bench.sh [장면 ...]   (기본 desk ring mix1 mix2 still desk_calib clutter gaps flat pour)
#   BIN=<pam-arm · ondevice 가 있는 폴더>(기본 target/release) · PORTS=<모델,정답 뷰어 포트>(기본 8166,8167: 실시간 8092 · 8093 과 겹치지 않게)
#   KEEP=1 이면 스트림(data/sim/bench_<장면>/*.mmf)을 남긴다. 기본은 잰 뒤 지운다.
# 결과: data/bench/objects_<시각>.tsv(한 줄 = 장면 · 깊이), 줄마다 bench.json 사본 data/bench/objects_<시각>/<장면>_<깊이>.json, 화면 표.
# 정의 · 읽는 법: docs/bench.md
set -u
BIN=${BIN:-target/release}
PORTS=${PORTS:-8166,8167}
SCENES=${*:-desk ring mix1 mix2 still desk_calib clutter gaps flat pour}
mkdir -p data/bench
# 실물 팔로 훑는 동안(data/bench/STOP)에는 시작하지 않는다
[ -e data/bench/STOP ] && { echo "data/bench/STOP 있음: 실시간 훑기 중이라 멈춤" >&2; exit 1; }
T=$(date +%Y%m%d_%H%M%S)
OUT=data/bench/objects_$T.tsv
mkdir -p "data/bench/objects_$T"
bad=0

# json 의 summary 블록에서 키 값(키 이름은 summary 안에서만 쓰임)
num() { grep -o "\"$2\": *[-0-9.eEnul+]*" "$1" | head -1 | sed 's/.*: *//'; }

printf 'scene\tdepth\ttruth\tmem\tP@.25\tR@.25\tF1@.25\tP@.5\tR@.5\tF1@.5\tmAP\tposAP@2cm\tposAP@1cm\tmeanIoU\tcover\tspill\tvoxIoU\tvoxCover\tvoxSpill\t|size|%%\txy_mm\t|z|_mm\tnames\n' > "$OUT"
for s in $SCENES; do
  n=bench_$s
  echo "== $s" >&2
  "$BIN/pam-arm" scan "arm/scenes/$s.txt" --name "$n" --ports "$PORTS" --exit > "data/bench/objects_$T/$n.log" 2>&1 || { echo "scan 실패: $s (data/bench/objects_$T/$n.log)" >&2; printf '%s\t-\tFAIL\n' "$s" >> "$OUT"; bad=1; continue; }
  for d in gt model; do
    m=data/memory/${n}_$d
    "$BIN/pam-arm" bench "arm/scenes/$s.txt" "$m" > "data/bench/objects_$T/${s}_$d.txt" 2>&1 && [ -f "$m/bench.json" ] || { printf '%s\t%s\tFAIL\n' "$s" "$d" >> "$OUT"; bad=1; continue; }
    j=data/bench/objects_$T/${s}_$d.json
    cp "$m/bench.json" "$j"
    printf '%s\t%s' "$s" "$d" >> "$OUT"
    for k in n_truth n_mem p25 r25 f1_25 p50 r50 f1_50 map pos_ap20 pos_ap10 mean_iou mean_cover mean_spill mean_vox_iou mean_vox_cover mean_vox_spill mean_abs_size_pct mean_xy_mm mean_abs_z_mm; do
      printf '\t%s' "$(num "$j" "$k")" >> "$OUT"
    done
    printf '\t%s/%s\n' "$(num "$j" names_right)" "$(num "$j" names_judged)" >> "$OUT"
  done
  [ "${KEEP:-0}" = 1 ] || rm -f "data/sim/$n/gt.mmf" "data/sim/$n/model.mmf"
done
column -t -s $'\t' "$OUT"
echo "표: $OUT  (물체마다: data/bench/objects_$T/<장면>_<깊이>.txt · .json)" >&2
exit "$bad"
