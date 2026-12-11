#!/usr/bin/env bash
# 온라인 재연결 실험 (github_posts/issue_online_relink.md): val 전체, 같은 검출 캐시, 고정 설정.
#   bash run_relink.sh                # 정확도 -> TrackEval
#   STEP=timing bash run_relink.sh    # A, R 단독 순차 실행 시간
set -euo pipefail
OCC_ROOT="${OCC_ROOT:-$HOME/occ}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; OCCFLOW="$(dirname "$HERE")"
REPO="$OCC_ROOT/HybridSORT"; PY="$OCC_ROOT/venv/bin/python"; EVAL_PY="$OCC_ROOT/trackeval_venv/bin/python"
VAL="$OCC_ROOT/data/val"; DET_CACHE="${DET_CACHE:-$OCC_ROOT/results/det_cache}"
OUT="${OUT:-$OCC_ROOT/results_relink}"; JOBS="${JOBS:-10}"; STEP="${STEP:-accuracy}"
SEQS="$(tail -n +2 "$OCC_ROOT/data/val_seqmap.txt" | tr -d '\r' | xargs)"
export PYTHONPATH="$REPO" MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 REPO PY OCCFLOW OCC_ROOT DET_CACHE
MODES="oa_sort,oa_relink_null,oa_relink,oa_relink_inlist,oa_relink_grave"

run_one() {  # seq root modes
  (cd "$REPO" && "$PY" "$OCCFLOW/occflow/integration/run_oa_flow.py" --repo "$REPO" --code_dir "$OCC_ROOT/code_dir" \
     --det_cache "$DET_CACHE" --output "$2" --sequence "$1" --modes "$3" --no_debug) > "$2/logs/$1.log" 2>&1 \
     || { echo "FAIL $1"; tail -5 "$2/logs/$1.log"; }
}
export -f run_one

if [[ "$STEP" == timing ]]; then
  root="$OUT/timing"; mkdir -p "$root/logs"
  for seq in $SEQS; do run_one "$seq" "$root" "oa_sort,oa_relink"; done
  "$PY" - "$root" <<'PY'
import json, sys, glob, os
tot = {}
for f in glob.glob(os.path.join(sys.argv[1], "*_summary.json")):
    for m, v in json.load(open(f))["modes"].items():
        tot[m] = tot.get(m, 0) + v["track_sec"]
print({k: round(v, 1) for k, v in tot.items()}, "ratio", round(tot["oa_relink"] / tot["oa_sort"], 3))
json.dump(tot, open(os.path.join(sys.argv[1], "timing.json"), "w"), indent=2)
PY
  exit 0
fi

root="$OUT/runs"; mkdir -p "$root/logs"
echo "$SEQS" | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {} "$root" "$MODES"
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
