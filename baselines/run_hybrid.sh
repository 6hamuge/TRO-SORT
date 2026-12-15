#!/usr/bin/env bash
# Hybrid-SORT 를 같은 검출 캐시로 돌리고 평가한다. OA-SORT 와 같은 실행 경로(run_oa_flow.py)에서 모드만 hybrid 다.
#
#   bash baselines/run_hybrid.sh val      # DanceTrack val
#   bash baselines/run_hybrid.sh sports   # SportsMOT val
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SPLIT=${1:?val 또는 sports}

: "${PY:=python}"
: "${EPY:=$PY}"
: "${HYBRIDSORT:=/root/occ/HybridSORT}"
: "${CODE_DIR:=/root/occ/code_dir}"        # OA-SORT 구현 폴더 (run_oa_flow.py --code_dir)
: "${EVAL_CODE:=$HERE/../margin_signal}"
: "${OUT:=/root/occ/baselines}"
RUN=$HERE/../occflow/occflow/integration/run_oa_flow.py

if [[ $SPLIT == val ]]; then
  : "${CACHE:=/root/occ/results/det_cache}"; : "${DATA:=/root/occ/data/val}"; : "${SEQMAP:=/root/occ/data/val_seqmap.txt}"
else
  : "${CACHE:=/root/occ/curie/det_cache_sportsmot}"; : "${DATA:=/root/occ/curie/sportsmot/extract/val}"
  : "${SEQMAP:=/root/occ/curie/sportsmot/val_seqmap.txt}"
fi
RES=$OUT/hybrid_$SPLIT
mkdir -p "$RES/logs"
export PYTHONPATH=$HYBRIDSORT MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YOLOX_DATADIR=$HYBRIDSORT/datasets

tail -n +2 "$SEQMAP" | while read -r seq; do
  [[ -f $RES/hybrid/$seq.txt ]] && continue
  echo "$seq"
done | xargs -P 8 -I{} bash -c "cd '$HYBRIDSORT' && $PY '$RUN' --repo '$HYBRIDSORT' --code_dir '$CODE_DIR' \
    --det_cache '$CACHE' --output '$RES' --sequence {} --modes hybrid --no_debug > '$RES/logs/{}.log' 2>&1 || echo FAIL {}"
echo "files: $(ls "$RES/hybrid" | wc -l)"

cd "$EVAL_CODE" && PYTHONPATH= $EPY eval_modes.py --gt_root "$DATA" --seqmap "$SEQMAP" --work "$OUT/eval_${SPLIT}_hy" \
  --tracker Hybrid-SORT="$RES/hybrid"
PYTHONPATH= $EPY "$HERE/deta.py" "$OUT/eval_${SPLIT}_hy"
