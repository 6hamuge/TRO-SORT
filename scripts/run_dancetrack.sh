#!/usr/bin/env bash
# TRO-SORT on DanceTrack, end to end. Run occflow/scripts/setup_wsl.sh first.
#   bash scripts/run_dancetrack.sh                          # val 25 sequences
#   SEQS="dancetrack0004 dancetrack0047" bash scripts/run_dancetrack.sh   # a few sequences
# Steps: (1) YOLOX detection (cached) + OA-SORT and OA-SORT + R-grave
#        (2) multi-frame relink on the R-grave output = TRO-SORT
#        (3) TrackEval (HOTA, AssA, IDF1, IDSW) for all three
# Output: $OUT/runs/{oa_sort,oa_relink_grave,tro_sort}/<seq>.txt (MOT format), $OUT/eval.txt
set -euo pipefail

OCC_ROOT="${OCC_ROOT:-$HOME/occ}"
TRO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"         # this repository
REPO="$OCC_ROOT/HybridSORT"
PY="$OCC_ROOT/venv/bin/python"
EVAL_PY="$OCC_ROOT/trackeval_venv/bin/python"
CODE_DIR="$OCC_ROOT/code_dir"
SPLIT="${SPLIT:-val}"
GT="$OCC_ROOT/data/$SPLIT"
CK="$REPO/pretrained/bytetrack_dance_model.pth.tar"
EXP="$REPO/exps/example/mot/yolox_dancetrack_val_hybrid_sort.py"
OUT="${OUT:-$OCC_ROOT/results_tro}"
DET_CACHE="${DET_CACHE:-$OUT/det_cache}"

for f in "$PY" "$CK" "$EXP" "$CODE_DIR/oa_sort_impl.py" "$OCC_ROOT/data/${SPLIT}_seqmap.txt"; do
  [[ -e "$f" ]] || { echo "missing $f (run occflow/scripts/setup_wsl.sh first)"; exit 1; }
done
mkdir -p "$OUT/runs" "$OUT/logs" "$DET_CACHE"
SEQS="${SEQS:-$(tail -n +2 "$OCC_ROOT/data/${SPLIT}_seqmap.txt" | tr -d '\r' | xargs)}"
SM="$OUT/seqmap.txt"; { echo name; printf "%s\n" $SEQS; } > "$SM"
export PYTHONPATH="$REPO" MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLOX_DATADIR="$REPO/datasets"

echo "== 1) detection + OA-SORT / R-grave ($(echo $SEQS | wc -w) sequences)"
n=0
for seq in $SEQS; do
  n=$((n + 1))
  if [[ -s "$OUT/runs/oa_sort/$seq.txt" && -s "$OUT/runs/oa_relink_grave/$seq.txt" ]]; then
    echo "  [$n] $seq (done before, skipped)"; continue
  fi
  echo "  [$n] $seq"
  (cd "$REPO" && "$PY" "$TRO/occflow/occflow/integration/run_oa_flow.py" --repo "$REPO" --code_dir "$CODE_DIR" \
     --det_cache "$DET_CACHE" --output "$OUT/runs" --sequence "$seq" --modes oa_sort,oa_relink_grave \
     --frames "$GT/$seq/img1" --weights "$CK" --config "$EXP" --fp16 --no_debug) > "$OUT/logs/$seq.log" 2>&1 \
    || { echo "FAILED $seq, last lines of $OUT/logs/$seq.log:"; tail -20 "$OUT/logs/$seq.log"; exit 1; }
done
rm -rf "$OUT/runs/demo_tmp"

echo "== 2) multi-frame relink (online, K=5, W=90, max_cost=2.0)"
"$PY" "$TRO/margin_signal/relink_stream.py" --res "$OUT/runs/oa_relink_grave" --seqmap "$SM" --out "$OUT/runs/tro_sort"

if [[ ! -s "$GT/$(echo $SEQS | cut -d' ' -f1)/gt/gt.txt" ]]; then
  echo "no ground truth for $SPLIT: skipping evaluation. Results: $OUT/runs/tro_sort"; exit 0
fi
echo "== 3) TrackEval"
PYTHONPATH= "$EVAL_PY" "$TRO/margin_signal/eval_modes.py" --gt_root "$GT" --seqmap "$SM" --work "$OUT/eval" \
  --tracker OA-SORT="$OUT/runs/oa_sort" R-grave="$OUT/runs/oa_relink_grave" TRO-SORT="$OUT/runs/tro_sort" \
  2>&1 | grep -A4 "^tracker" | tee "$OUT/eval.txt"
echo "done -> $OUT (metrics: $OUT/eval/metrics.json)"
