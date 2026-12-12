#!/usr/bin/env bash
# 끊기 오라클: val, train 전체 실행 -> 동일성 확인 -> TrackEval·WIP·쌍대 검정
set -uo pipefail
O=/root/occ; C=$O/curie; HS=$O/HybridSORT; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python
ST=$C/logs/cut_run2.status; st(){ echo "$(date '+%F %T') $*" >> $ST; }
export PYTHONPATH=$HS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
for split in val train; do
  if [ $split = val ]; then CACHE=$O/results/det_cache; A=$O/results_ae/runs/A/oa_sort; RG=$O/results_relink/runs/oa_relink_grave; R=$O/results_relink/runs/oa_relink
  else CACHE=$C/det_cache_train; A=$C/train_relink/oa_sort; RG=$C/train_relink/oa_relink_grave; R=$C/train_relink/oa_relink; fi
  GT=$O/data/$split; SM=$O/data/${split}_seqmap.txt; OUT=$C/cut_$split; mkdir -p $OUT/logs
  st "$split runs start"
  export HS PY C O CACHE GT OUT
  tail -n +2 $SM | tr -d '\r' | xargs -P 8 -I{} bash -c 'cd $HS && $PY $C/cut_oracle.py --repo $HS --code_dir $O/code_dir --occflow $C/occflow_snapshot --det_cache $CACHE --gt_root $GT --sequence {} --output $OUT --modes cutc,cutc_grave,cutc_relink,cuta,cuta_grave > $OUT/logs/{}.log 2>&1 || echo "FAIL {}"' >> $ST 2>&1
  bad=0
  st "$split runs done, cut_null_same=$((1-bad))"
  cd $C
  PYTHONPATH= $EPY eval_modes.py --gt_root $GT --seqmap $SM --work eval_cut_$split --tracker A=$A R-grave=$RG R=$R REDIR=$OUT/cut REDIR+R-grave=$OUT/cut_grave CUTc=$OUT/cutc CUTc+R-grave=$OUT/cutc_grave CUTc+R=$OUT/cutc_relink CUTa=$OUT/cuta CUTa+R-grave=$OUT/cuta_grave > $OUT/eval.log 2>&1 || st "FAIL eval $split"
  PYTHONPATH= $EPY paired_test.py --work eval_cut_$split --base R-grave --cmp CUTc+R-grave CUTa+R-grave > $OUT/paired_vs_rgrave.log 2>&1 || st "FAIL paired $split"
  cp eval_cut_$split/paired_test.json $OUT/paired_vs_rgrave.json
  PYTHONPATH= $EPY paired_test.py --work eval_cut_$split --base A --cmp CUTc CUTc+R-grave CUTc+R CUTa CUTa+R-grave > $OUT/paired_vs_A.log 2>&1 || st "FAIL paired A $split"
  st "$split eval done"
done
st "DONE"
