#!/usr/bin/env bash
# 마무리 실험: (1) 목록 안 재연결도 '새 칼만 상태 + 옛 ID'(oa_relink_fresh)  (2) 같은 모듈을 Hybrid-SORT 위에 (hy_*)
#   bash run_final.sh  -> 추적 -> 동일성 검사 -> TrackEval
set -euo pipefail
OCC_ROOT="${OCC_ROOT:-$HOME/occ}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; OCCFLOW="$(dirname "$HERE")"
REPO="$OCC_ROOT/HybridSORT"; PY="$OCC_ROOT/venv/bin/python"; EVAL_PY="$OCC_ROOT/trackeval_venv/bin/python"
VAL="$OCC_ROOT/data/val"; DET_CACHE="${DET_CACHE:-$OCC_ROOT/results/det_cache}"
OUT="${OUT:-$OCC_ROOT/results_final}"; JOBS="${JOBS:-10}"
OLD="${OLD:-$OCC_ROOT/results_relink/runs}"
SEQS="$(tail -n +2 "$OCC_ROOT/data/val_seqmap.txt" | tr -d '\r' | xargs)"
export PYTHONPATH="$REPO" MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 REPO PY OCCFLOW OCC_ROOT DET_CACHE
MODES="hybrid,oa_sort,oa_relink,oa_relink_grave,oa_relink_fresh,hy_relink_null,hy_relink,hy_relink_grave,hy_relink_fresh"

run_one() {  # seq root modes
  (cd "$REPO" && "$PY" "$OCCFLOW/occflow/integration/run_oa_flow.py" --repo "$REPO" --code_dir "$OCC_ROOT/code_dir" \
     --det_cache "$DET_CACHE" --output "$2" --sequence "$1" --modes "$3" --no_debug) > "$2/logs/$1.log" 2>&1 \
     || { echo "FAIL $1"; tail -5 "$2/logs/$1.log"; }
}
export -f run_one

root="$OUT/runs"; mkdir -p "$root/logs"
echo "$SEQS" | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {} "$root" "$MODES"

echo "== 동일성 검사"
chk() { local n=0; for s in $SEQS; do cmp -s "$1/$s.txt" "$2/$s.txt" || n=$((n+1)); done; echo "$3: 다른 시퀀스 $n / 25"; }
chk "$root/hybrid" "$root/hy_relink_null" "hybrid == hy_relink_null"
[[ -d "$OLD" ]] && { chk "$root/oa_relink" "$OLD/oa_relink" "oa_relink == 이전 실행"
                     chk "$root/oa_relink_grave" "$OLD/oa_relink_grave" "oa_relink_grave == 이전 실행"
                     chk "$root/oa_sort" "$OLD/oa_sort" "oa_sort == 이전 실행"; }

EVAL="$OUT/eval"; rm -rf "$EVAL"; mkdir -p "$EVAL/gt"; printf "name\n" > "$EVAL/seqmap.txt"
for seq in $SEQS; do
  mkdir -p "$EVAL/gt/$seq/gt"; cp "$VAL/$seq/seqinfo.ini" "$EVAL/gt/$seq/"; cp "$VAL/$seq/gt/gt.txt" "$EVAL/gt/$seq/gt/"
  echo "$seq" >> "$EVAL/seqmap.txt"
  for m in ${MODES//,/ }; do mkdir -p "$EVAL/trackers/$m/data"; cp "$root/$m/$seq.txt" "$EVAL/trackers/$m/data/"; done
done
(PYTHONPATH= "$EVAL_PY" "$OCCFLOW/occflow/integration/evaluate_modes.py" "$EVAL" "$MODES") > "$OUT/eval.log" 2>&1 \
  || { tail -20 "$OUT/eval.log"; exit 1; }
"$PY" - "$root" "$EVAL" <<'PY'
import json, sys, glob, os, collections
st = collections.defaultdict(collections.Counter)
for f in glob.glob(os.path.join(sys.argv[1], "*_summary.json")):
    for m, v in json.load(open(f))["modes"].items():
        st[m].update({k: c for k, c in v.get("oa_stats", {}).items() if k.startswith("relink")})
d = json.load(open(os.path.join(sys.argv[2], "metrics.json")))
for k, v in d.items():
    v = v["COMBINED_SEQ"]
    print("%-18s HOTA %.2f AssA %.2f IDF1 %.2f IDSW %d  %s" % (k, v["HOTA"], v["AssA"], v["IDF1"], v["IDSW"], dict(st[k])))
PY
echo "done -> $OUT"
