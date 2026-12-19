#!/usr/bin/env bash
# 물체 기억 벤치(관문과 따로): 장면마다 pam-arm scan(정답 깊이 + 모델 깊이) → pam-arm bench 로 정답 물체와 견준 표 한 장.
# 쓰는 법(저장소 뿌리에서):  arm/bench.sh [장면 ...]
#   장면 = arm/scenes/<장면>.txt. "A+B" 는 A 를 훑은 뒤 B 를 이어 훑음(--then arm/scenes/B.txt, 판정은 B 로).
#   대본 장면(손 · 옮김)은 판정을 스캔이 쓴 끝 장면(data/sim/bench_<장면>/final.txt)으로.
#   기본: 훑기 10 개(desk ring mix1 mix2 still desk_calib clutter gaps flat pour) + 도중에 놓인 물체 4 개(moved_carry moved_scan desk+forget/desk_move desk+forget/desk_cover)
#   BIN=<pam-arm · ondevice 가 있는 폴더>(기본 target/release) · PORTS=<모델,정답 뷰어 포트>(기본 8168,8169: 실시간 8092 · 8093 · 실물 팔 8166 · 8167 과 겹치지 않게)
#   KEEP=1 이면 스트림(data/sim/bench_<장면>/*.mmf)을 남긴다. 기본은 잰 뒤 지운다.
# 결과: data/bench/objects_<시각>.tsv(한 줄 = 장면 · 깊이), 줄마다 bench.json 사본 data/bench/objects_<시각>/<장면>_<깊이>.json, 화면 표.
# 정의 · 읽는 법: docs/bench.md
set -u
BIN=${BIN:-target/release}
PORTS=${PORTS:-8168,8169}
SCENES=${*:-desk ring mix1 mix2 still desk_calib clutter gaps flat pour moved_carry moved_scan desk+forget/desk_move desk+forget/desk_cover}
mkdir -p data/bench
# 실물 팔로 훑는 동안(data/bench/STOP)에는 시작하지 않는다
[ -e data/bench/STOP ] && { echo "data/bench/STOP 있음: 실시간 훑기 중이라 멈춤" >&2; exit 1; }
T=$(date +%Y%m%d_%H%M%S)
OUT=data/bench/objects_$T.tsv
mkdir -p "data/bench/objects_$T"
bad=0

# json 의 summary 블록에서 키 값(키 이름은 summary 안에서만 쓰임)
num() { grep -o "\"$2\": *[-0-9.eEnul+]*" "$1" | head -1 | sed 's/.*: *//'; }

printf 'scene\tdepth\ttruth\tmem\tunseen\tP@.25\tR@.25\tR_seen@.25\tF1@.25\tP@.5\tR@.5\tF1@.5\tmAP\tposAP@2cm\tposAP@1cm\tgood\tmeanIoU\tcover\tspill\tvoxIoU\tvoxCover\tvoxSpill\t|size|%%\txy_mm\t|z|_mm\treg_n\treg_med_s\treg_p90_s\treg_never\tnew_n\tnew_med_s\tnew_p90_s\tnew_never\tnames\n' > "$OUT"
for spec in $SCENES; do
  a=${spec%%+*}
  b=; [ "$a" != "$spec" ] && b=${spec#*+}
  s=$(echo "$spec" | tr '+/' '__')
  n=bench_$s
  args=("arm/scenes/$a.txt" --name "$n" --ports "$PORTS" --exit)
  [ -n "$b" ] && args+=(--then "arm/scenes/$b.txt")
  echo "== $spec" >&2
  "$BIN/pam-arm" scan "${args[@]}" > "data/bench/objects_$T/$n.log" 2>&1 || { echo "scan 실패: $spec (data/bench/objects_$T/$n.log)" >&2; printf '%s\t-\tFAIL\n' "$s" >> "$OUT"; bad=1; continue; }
  # 판정 장면: 이어 훑은 B, 대본이 옮긴 장면은 끝 자리 장면, 그 밖에는 A
  judge=arm/scenes/$a.txt
  [ -n "$b" ] && judge=arm/scenes/$b.txt
  [ -z "$b" ] && [ -f "data/sim/$n/final.txt" ] && judge=data/sim/$n/final.txt
  for d in gt model; do
    m=data/memory/${n}_$d
    "$BIN/pam-arm" bench "$judge" "$m" > "data/bench/objects_$T/${s}_$d.txt" 2>&1 && [ -f "$m/bench.json" ] || { printf '%s\t%s\tFAIL\n' "$s" "$d" >> "$OUT"; bad=1; continue; }
    j=data/bench/objects_$T/${s}_$d.json
    cp "$m/bench.json" "$j"
    printf '%s\t%s' "$s" "$d" >> "$OUT"
    for k in n_truth n_mem n_unseen p25 r25 r25_seen f1_25 p50 r50 f1_50 map pos_ap20 pos_ap10 n_good mean_iou mean_cover mean_spill mean_vox_iou mean_vox_cover mean_vox_spill mean_abs_size_pct mean_xy_mm mean_abs_z_mm reg_n reg_med_s reg_p90_s reg_never reg_new_n reg_new_med_s reg_new_p90_s reg_new_never; do
      printf '\t%s' "$(num "$j" "$k")" >> "$OUT"
    done
    printf '\t%s/%s\n' "$(num "$j" names_right)" "$(num "$j" names_judged)" >> "$OUT"
  done
  [ "${KEEP:-0}" = 1 ] || rm -f "data/sim/$n/gt.mmf" "data/sim/$n/model.mmf"
done
column -t -s $'\t' "$OUT"
echo "표: $OUT  (물체마다: data/bench/objects_$T/<장면>_<깊이>.txt · .json)" >&2
exit "$bad"
