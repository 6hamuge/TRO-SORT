#!/usr/bin/env bash
# 노이즈 오라클 추가 격자: cut_noise.sh 가 끝나면 실행 -> 전체 격자 다시 평가
set -uo pipefail
O=/root/occ; C=$O/curie; HS=$O/HybridSORT; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python
ST=$C/logs/cut_noise.status; st(){ echo "$(date '+%F %T') $*" >> $ST; }
until grep -q DONE $ST 2>/dev/null; do sleep 60; done
export PYTHONPATH=$HS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
CACHE=$O/results/det_cache; A=$O/results_ae/runs/A/oa_sort; RG=$O/results_relink/runs/oa_relink_grave
GT=$O/data/val; SM=$O/data/val_seqmap.txt; OUT=$C/cutn_val
CHUNKS="cutn_r0.25_f0.01,cutn_r0.25_f0.02,cutn_r0.25_f0.05
cutn_r0.5_f0.1,cutn_r0.5_f0.05_b5"
ALL="cutn_r0.75_f0 cutn_r0.5_f0 cutn_r0.25_f0 cutn_r1_f0.01 cutn_r1_f0.02 cutn_r1_f0.05 cutn_r0.75_f0.01 cutn_r0.75_f0.02 cutn_r0.75_f0.05 cutn_r0.5_f0.01 cutn_r0.5_f0.02 cutn_r0.5_f0.05 cutn_r1_f0.1 cutn_r0.75_f0.1 cutn_r0.75_f0.02_b5 cutn_r0.75_f0.05_b5 cutn_r0.75_f0.1_b5 $(echo "$CHUNKS" | tr ',\n' '  ')"
st "extra runs start"
export HS PY C O CACHE GT OUT
JOBS=$(for s in $(tail -n +2 $SM | tr -d '\r'); do k=10; echo "$CHUNKS" | while read m; do k=$((k+1)); echo "$s $k $m"; done; done)
echo "$JOBS" | xargs -P 8 -L 1 bash -c 'cd $HS && $PY $C/cut_oracle.py --repo $HS --code_dir $O/code_dir --occflow $C/occflow_snapshot --det_cache $CACHE --gt_root $GT --sequence $0 --tag _$1 --output $OUT --modes $2 > $OUT/logs/$0_$1.log 2>&1 || echo "FAIL $0 $1"' >> $ST 2>&1
st "extra runs done"
cd $C
TR="A=$A R-grave=$RG cutn_r1_f0=$C/cut_val/cutc_grave"; CMP="cutn_r1_f0"
for m in $ALL; do TR="$TR $m=$OUT/$m"; CMP="$CMP $m"; done
PYTHONPATH= $EPY eval_modes.py --gt_root $GT --seqmap $SM --work eval_cutn_val --tracker $TR > $OUT/eval_all.log 2>&1 || st "FAIL eval all"
PYTHONPATH= $EPY paired_test.py --work eval_cutn_val --base R-grave --cmp $CMP > $OUT/paired_all.log 2>&1 || st "FAIL paired all"
cp eval_cutn_val/paired_test.json $OUT/paired_all.json
st "ALL DONE"
