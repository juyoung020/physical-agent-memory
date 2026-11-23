#!/usr/bin/env bash
# 오프라인 재생 검증(팔을 움직이지 않음). 결과: $OUT/{A,B,C}.json, 기억 폴더 $OUT/{mAB,mC}
#   A: 쓸기 1 + 데모 0–21 (빈 기억에서)                → 멈춤(저장)
#   B: 같은 기억을 다시 읽어 데모 22–43 + 쓸기 2, 시각 +1 일(다음 날)
#   C: 같은 입력을 끊지 않고 한 번에(비교용)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-data/validate}
EP=${EP:-cuda}
D=~/skillarm/vla/data
B=target/release/pam
rm -rf "$OUT"; mkdir -p "$OUT"
$B run --ep $EP --replay $D/real_depth/sweep_1123 --replay $D/real_demo/eraser_1123 --eps 0-21 --mem $OUT/mAB --eval $OUT/A.json 2> $OUT/A.log
$B run --ep $EP --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --eps 22-43 --time-offset 86400 --mem $OUT/mAB --eval $OUT/B.json 2> $OUT/B.log
$B run --ep $EP --replay $D/real_depth/sweep_1123 --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --mem $OUT/mC --eval $OUT/C.json 2> $OUT/C.log
