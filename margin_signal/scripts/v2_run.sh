#!/usr/bin/env bash
# V2 고정 설정: val, train 에서 R-grave 출력 위에 적용 -> 평가 -> R-grave 대비 쌍대 검정
set -uo pipefail
O=/root/occ; C=$O/curie; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python
ARGS="--K 10 --W 30 --max_cost 1.0 --margin 0.5 --contact 0 --lam 1.0 --cap 10 --vel_len 5"
cd $C
for split in val train; do
  if [ $split = val ]; then A=$O/results_ae/runs/A/oa_sort; RG=$O/results_relink/runs/oa_relink_grave
  else A=$C/train_relink/oa_sort; RG=$C/train_relink/oa_relink_grave; fi
  GT=$O/data/$split; SM=$O/data/${split}_seqmap.txt; OUT=$C/v2final_$split
  $PY relink_delayed.py --res $RG --seqmap $SM --out $OUT/null --max_cost -1 > /dev/null
  d=0; for f in $RG/*.txt; do cmp -s $f $OUT/null/$(basename $f) || d=$((d+1)); done; echo "$split null diff=$d"
  $PY relink_delayed.py --res $RG --seqmap $SM --out $OUT/v2 --gt_root $GT $ARGS
  $PY relink_delayed.py --res $A --seqmap $SM --out $OUT/v2_onA --gt_root $GT $ARGS
  PYTHONPATH= $EPY eval_modes.py --gt_root $GT --seqmap $SM --work eval_v2final_$split --tracker A=$A R-grave=$RG V2=$OUT/v2 V2onA=$OUT/v2_onA 2>&1 | grep -A5 "^tracker"
  PYTHONPATH= $EPY paired_test.py --work eval_v2final_$split --base R-grave --cmp V2 V2onA 2>&1 | grep "diff="
  cp eval_v2final_$split/paired_test.json $OUT/paired_vs_rgrave.json
  cp eval_v2final_$split/metrics.json $OUT/metrics.json
done
