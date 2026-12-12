#!/usr/bin/env bash
# 0단계: val 25개에서 내부 마진 기록 -> A와 출력 동일성 확인 -> H5-1 기준 신호 비교
set -euo pipefail
O=/root/occ; HERE=/root/occ/curie; RUN=$HERE/margin_run
OCCFLOW=/mnt/c/Users/admin/yeonwoo/occflow
export PYTHONPATH=$O/HybridSORT OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $RUN/logs
SEQS="$(tail -n +2 $O/data/val_seqmap.txt | tr -d '\r' | xargs)"
cd $O/HybridSORT
printf "%s\n" $SEQS | xargs -P 10 -I{} sh -c "$O/venv/bin/python $HERE/log_internal_margin.py --repo $O/HybridSORT --code_dir $O/code_dir --det_cache $O/results/det_cache --sequence {} --output $RUN > $RUN/logs/{}.log 2>&1 || echo FAIL {}"
bad=0
for s in $SEQS; do cmp -s $RUN/oa_sort/$s.txt $O/results_ae/runs/A/oa_sort/$s.txt || { echo "DIFF $s"; bad=1; }; done
[ $bad = 0 ] && echo "all 25 outputs identical to A"
$O/venv/bin/python $HERE/compare_signals.py --occflow $OCCFLOW --gt_root $O/data/val --res $RUN/oa_sort --margins $RUN/margins --out $HERE/stage0_signals.json
