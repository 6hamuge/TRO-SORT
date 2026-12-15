#!/usr/bin/env bash
# SportsMOT val 외부 검증: 다운로드 완료 대기 -> 검출 캐시 + A / R-null / R-grave -> V2(고정 설정) -> 평가 -> 쌍대 검정
# 추적기·V2 설정은 DanceTrack 과 같고 다시 조정하지 않는다. 진행: $C/logs/sportsmot_run.status
set -uo pipefail
O=/root/occ; C=$O/curie; HS=$O/HybridSORT; PY=$O/venv/bin/python; EPY=$O/trackeval_venv/bin/python
SNAP=$C/occflow_snapshot; CACHE=$C/det_cache_sportsmot; RUNS=$C/sportsmot_runs; ST=$C/logs/sportsmot_run.status
CK=$C/weights/yolox_x_sports_train.pth.tar
EXP=$HS/exps/example/mot/yolox_dancetrack_val_hybrid_sort.py   # 검출 설정(YOLOX-X, 800x1440, conf 0.1, nms 0.7)이 MixSort SportsMOT exp 와 같음
st(){ echo "$(date '+%F %T') $*" >> $ST; }
until grep -q DONE $C/logs/sportsmot_get.status 2>/dev/null && grep -q DONE $C/logs/weights_get.status 2>/dev/null; do
  grep -q FAIL $C/logs/sportsmot_get.status 2>/dev/null && { st "FAIL: data download"; exit 1; }
  sleep 60; done
VAL=$(find $C/sportsmot/extract -maxdepth 4 -type d -name val | head -1)
SEQS=$(for d in $VAL/*/; do [ -f $d/gt/gt.txt ] && basename $d; done | sort)
SM=$C/sportsmot/val_seqmap.txt; { echo name; printf "%s\n" $SEQS; } > $SM
st "val dir=$VAL sequences=$(echo $SEQS | wc -w)"
mkdir -p $RUNS/logs
export PYTHONPATH=$HS MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLOX_DATADIR=$HS/datasets
for s in $SEQS; do
  [ -f $RUNS/oa_relink_grave/$s.txt ] && continue
  (cd $HS && $PY $SNAP/occflow/integration/run_oa_flow.py --repo $HS --code_dir $O/code_dir \
     --det_cache $CACHE --output $RUNS --sequence $s --modes oa_sort,oa_relink_null,oa_relink_grave,oa_relink \
     --frames $VAL/$s/img1 --weights $CK --config $EXP --fp16 --no_debug) > $RUNS/logs/$s.log 2>&1 || st "FAIL $s"
done
rm -rf $RUNS/demo_tmp
bad=0; for s in $SEQS; do cmp -s $RUNS/oa_relink_null/$s.txt $RUNS/oa_sort/$s.txt || bad=$((bad+1)); done
st "tracking done, Rnull_diff_files=$bad"
cd $C
ARGS="--K 10 --W 30 --max_cost 1.0 --margin 0.5 --contact 0 --lam 1.0 --cap 10 --vel_len 5"
$PY relink_delayed.py --res $RUNS/oa_relink_grave --seqmap $SM --out $RUNS/v2 --gt_root $VAL $ARGS > $RUNS/v2_stats.log 2>&1 || st "FAIL v2"
PYTHONPATH= $EPY eval_modes.py --gt_root $VAL --seqmap $SM --work eval_sportsmot --tracker A=$RUNS/oa_sort R-grave=$RUNS/oa_relink_grave R=$RUNS/oa_relink V2=$RUNS/v2 > $RUNS/eval.log 2>&1 || st "FAIL eval"
PYTHONPATH= $EPY paired_test.py --work eval_sportsmot --base R-grave --cmp V2 R > $RUNS/paired_vs_rgrave.log 2>&1 || st "FAIL paired"
cp eval_sportsmot/paired_test.json $RUNS/paired_vs_rgrave.json
PYTHONPATH= $EPY paired_test.py --work eval_sportsmot --base A --cmp R-grave V2 R > $RUNS/paired_vs_A.log 2>&1 || st "FAIL paired A"
cp eval_sportsmot/paired_test.json $RUNS/paired_vs_A.json
st "DONE"
