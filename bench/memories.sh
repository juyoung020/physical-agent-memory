#!/usr/bin/env bash
# 조건 B · C 의 PAM 기억(재생 5 개, 한 번에 하나): 인식 캐시가 끝난 뒤 빈 GPU 메모리 ≥ 7 GB 일 때만 하나 시작, 부족하면 5 분 뒤 다시.
# data/bench/STOP 파일이 있으면 진행 중인 것만 끝내고 멈춤
cd "$(dirname "$0")/.."
D=~/skillarm/vla/data
O=data/bench
P=target/release/pam
while pgrep -f 'pam-bench percept' >/dev/null; do sleep 20; done
freegpu(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $2-$1}'; }
run(){
  [ -e $O/STOP ] && { echo "stopped before $1"; exit 0; }
  [ -e $O/$1.done ] && return
  while [ "$(freegpu)" -lt 7000 ]; do echo "$(date +%T) wait gpu for $1 ($(freegpu) MB free)"; sleep 300; done
  echo "$(date +%T) start $1"; "${@:2}" 2> $O/$1.log; echo "$(date +%T) done $1 exit $?"; touch $O/$1.done
}
[ -e $O/A.done ] || rm -rf $O/mA
run A $P run --ep cuda --replay $D/real_depth/sweep_1123 --replay $D/real_demo/eraser_1123 --eps 0-21 --mem $O/mA --eval $O/A.json
[ -e $O/B.done ] || { rm -rf $O/mAB; cp -r $O/mA $O/mAB; }
run B $P run --ep cuda --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --eps 22-43 --time-offset 86400 --mem $O/mAB --eval $O/B.json
[ -e $O/C.done ] || rm -rf $O/mC
run C $P run --ep cuda --replay $D/real_demo/eraser_1123 --replay $D/real_depth/sweep_1123b --eps 22-43 --time-offset 86400 --mem $O/mC --eval $O/C.json
[ -e $O/W1.done ] || rm -rf $O/mW1
run W1 $P run --ep cuda --replay $D/real_depth/sweep_1123 --mem $O/mW1
[ -e $O/W2.done ] || rm -rf $O/mW2
run W2 $P run --ep cuda --replay $D/real_depth/sweep_1123b --mem $O/mW2
# 재시작 지점 더(11 · 33): 앞부분 기억 → (+1 일 이어 감 | 빈 기억) 으로 첫 4 에피소드
[ -e $O/P11.done ] || rm -rf $O/mP11
run P11 $P run --ep cuda --replay $D/real_depth/sweep_1123 --replay $D/real_demo/eraser_1123 --eps 0-10 --mem $O/mP11 --eval $O/P11.json
[ -e $O/B11.done ] || { rm -rf $O/mB11; cp -r $O/mP11 $O/mB11; }
run B11 $P run --ep cuda --replay $D/real_demo/eraser_1123 --eps 11-14 --time-offset 86400 --mem $O/mB11 --eval $O/B11.json
[ -e $O/C11.done ] || rm -rf $O/mC11
run C11 $P run --ep cuda --replay $D/real_demo/eraser_1123 --eps 11-14 --time-offset 86400 --mem $O/mC11 --eval $O/C11.json
[ -e $O/P33.done ] || { rm -rf $O/mP33; cp -r $O/mA $O/mP33; }
run P33 $P run --ep cuda --replay $D/real_demo/eraser_1123 --eps 22-32 --mem $O/mP33 --eval $O/P33.json
[ -e $O/B33.done ] || { rm -rf $O/mB33; cp -r $O/mP33 $O/mB33; }
run B33 $P run --ep cuda --replay $D/real_demo/eraser_1123 --eps 33-36 --time-offset 86400 --mem $O/mB33 --eval $O/B33.json
[ -e $O/C33.done ] || rm -rf $O/mC33
run C33 $P run --ep cuda --replay $D/real_demo/eraser_1123 --eps 33-36 --time-offset 86400 --mem $O/mC33 --eval $O/C33.json
echo ALLDONE
