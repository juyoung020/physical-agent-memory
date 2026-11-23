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
echo ALLDONE
