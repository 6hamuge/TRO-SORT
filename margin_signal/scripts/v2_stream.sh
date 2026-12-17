#!/usr/bin/env bash
# V2 스트리밍 구현 확인: DanceTrack val/train, SportsMOT val (고정 설정)
set -uo pipefail
# 이 기록을 만들 때의 relink_stream.py 기본값 (Delayed). 지금 기본값은 online K5 이므로 명시한다.
DELAYED="--online 0 --K 10 --W 30 --max_cost 1.0"
O=/root/occ; C=$O/curie; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python; cd $C
for split in val train sports; do
  case $split in
    val) A=$O/results_ae/runs/A/oa_sort; RG=$O/results_relink/runs/oa_relink_grave; OFF=$C/v2final_val/v2; GT=$O/data/val; SM=$O/data/val_seqmap.txt;;
    train) A=$C/train_relink/oa_sort; RG=$C/train_relink/oa_relink_grave; OFF=$C/v2final_train/v2; GT=$O/data/train; SM=$O/data/train_seqmap.txt;;
    sports) A=$C/sportsmot_runs/oa_sort; RG=$C/sportsmot_runs/oa_relink_grave; OFF=$C/sportsmot_runs/v2; GT=$C/sportsmot/extract/val; SM=$C/sportsmot/val_seqmap.txt;;
  esac
  OUT=$C/v2stream_$split
  $PY relink_stream.py --res $RG --seqmap $SM --out $OUT/null $DELAYED --max_cost -1
  d=0; for f in $RG/*.txt; do cmp -s $f $OUT/null/$(basename $f) || d=$((d+1)); done; echo "== $split null diff files=$d"
  $PY relink_stream.py --res $RG --seqmap $SM --out $OUT/rg_v2 $DELAYED
  $PY relink_stream.py --res $A --seqmap $SM --out $OUT/a_v2 $DELAYED
  PYTHONPATH= $EPY eval_modes.py --gt_root $GT --seqmap $SM --work eval_v2stream_$split --tracker A=$A R-grave=$RG V2off=$OFF V2=$OUT/rg_v2 V2onA=$OUT/a_v2 2>&1 | grep -A6 "^tracker"
  PYTHONPATH= $EPY paired_test.py --work eval_v2stream_$split --base A --cmp V2 2>&1 | grep "diff=" | sed 's/^/vsA  /'
  cp eval_v2stream_$split/paired_test.json $OUT/paired_vs_A.json
  PYTHONPATH= $EPY paired_test.py --work eval_v2stream_$split --base R-grave --cmp V2 V2onA 2>&1 | grep "diff=" | sed 's/^/vsRG /'
  cp eval_v2stream_$split/paired_test.json $OUT/paired_vs_rgrave.json; cp eval_v2stream_$split/metrics.json $OUT/metrics.json
done
