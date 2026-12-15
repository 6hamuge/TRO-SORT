#!/usr/bin/env bash
# V1: inlist_fresh (목록 안 재연결도 새 칼만 + 옛 ID). val, train 실행 -> 평가 -> R-grave 대비 쌍대 검정
set -uo pipefail
O=/root/occ; C=$O/curie; HS=$O/HybridSORT; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python; SNAP=$C/occflow_snapshot
ST=$C/logs/v1_fresh.status; st(){ echo "$(date '+%F %T') $*" >> $ST; }
export PYTHONPATH=$HS MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for split in val train; do
  if [ $split = val ]; then CACHE=$O/results/det_cache; A=$O/results_ae/runs/A/oa_sort; RG=$O/results_relink/runs/oa_relink_grave; R=$O/results_relink/runs/oa_relink
  else CACHE=$C/det_cache_train; A=$C/train_relink/oa_sort; RG=$C/train_relink/oa_relink_grave; R=$C/train_relink/oa_relink; fi
  GT=$O/data/$split; SM=$O/data/${split}_seqmap.txt; OUT=$C/v1_$split; mkdir -p $OUT/logs
  st "$split runs start"
  export HS PY SNAP O CACHE OUT
  tail -n +2 $SM | tr -d '\r' | xargs -P 6 -I{} bash -c 'cd $HS && $PY $SNAP/occflow/integration/run_oa_flow.py --repo $HS --code_dir $O/code_dir --det_cache $CACHE --output $OUT --sequence {} --modes oa_relink --set relink.inlist_fresh=true --tag _fresh --no_debug > $OUT/logs/{}.log 2>&1 || echo "FAIL {}"' >> $ST 2>&1
  st "$split runs done ($(ls $OUT/oa_relink_fresh/*.txt 2>/dev/null | wc -l) files)"
  cd $C
  PYTHONPATH= $EPY eval_modes.py --gt_root $GT --seqmap $SM --work eval_v1_$split --tracker A=$A R-grave=$RG R=$R R-fresh=$OUT/oa_relink_fresh > $OUT/eval.log 2>&1 || st "FAIL eval $split"
  PYTHONPATH= $EPY paired_test.py --work eval_v1_$split --base R-grave --cmp R-fresh R > $OUT/paired_vs_rgrave.log 2>&1 || st "FAIL paired $split"
  cp eval_v1_$split/paired_test.json $OUT/paired_vs_rgrave.json
  st "$split eval done"
done
st "DONE"
