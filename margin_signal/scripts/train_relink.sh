#!/usr/bin/env bash
# train 검증: 캐시가 끝나길 기다린 뒤 A / R-null / R / R-grave 를 같은 검출 캐시로 돌리고 평가.
set -uo pipefail
O=/root/occ; C=$O/curie; HS=$O/HybridSORT; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python
SNAP=$C/occflow_snapshot; CACHE=$C/det_cache_train; T=$O/data/train; SM=$O/data/train_seqmap.txt
OUT=$C/train_relink; ST=$C/logs/train_relink.status
st(){ echo "$(date '+%F %T') $*" >> $ST; }
until grep -q DONE $C/logs/train_cache.status; do sleep 60; done
st "cache done, start relink runs"
mkdir -p $OUT/logs
SEQS="$(tail -n +2 $SM | tr -d '\r' | xargs)"
export PYTHONPATH=$HS MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HS PY SNAP O CACHE OUT
run_one(){ cd $HS && $PY $SNAP/occflow/integration/run_oa_flow.py --repo $HS --code_dir $O/code_dir \
  --det_cache $CACHE --output $OUT --sequence $1 --modes oa_sort,oa_relink_null,oa_relink,oa_relink_grave --no_debug \
  > $OUT/logs/$1.log 2>&1 || echo "FAIL $1"; }
export -f run_one
printf "%s\n" $SEQS | xargs -P 8 -I{} bash -c 'run_one {}' >> $ST 2>&1
st "runs done"
bad=0; badn=0
for s in $SEQS; do
  cmp -s $OUT/oa_sort/$s.txt $C/train_runs/oa_sort/$s.txt || { st "A differs from cache run: $s"; bad=1; }
  cmp -s $OUT/oa_relink_null/$s.txt $OUT/oa_sort/$s.txt || { st "R-null differs: $s"; badn=1; }
done
st "check A_same=$((1-bad)) Rnull_same=$((1-badn))"
cd $C
PYTHONPATH= $EPY eval_modes.py --gt_root $T --seqmap $SM --work eval_train --tracker A=$OUT/oa_sort R=$OUT/oa_relink R-grave=$OUT/oa_relink_grave > $OUT/eval.log 2>&1 || st "FAIL eval"
PYTHONPATH= $EPY paired_test.py --work eval_train --base A --cmp R-grave R > $OUT/paired.log 2>&1 || st "FAIL paired"
cp eval_train/paired_test.json paired_test_train.json 2>/dev/null
$PY compare_signals.py --occflow $SNAP --gt_root $T --res $C/train_runs/oa_sort --margins $C/train_runs/margins \
  --out $C/train_signals.json > $OUT/signals.log 2>&1 || st "FAIL signals"
st "DONE"
