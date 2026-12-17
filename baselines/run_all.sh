#!/usr/bin/env bash
# ByteTrack / OC-SORT / DeepSORT 를 DanceTrack val, SportsMOT val 에서 돌리고, OA-SORT·TRO-SORT 와 같은 표로 평가한다.
#
#   bash baselines/run_all.sh smoke   # 시퀀스 1개로 동작 확인
#   bash baselines/run_all.sh         # 전체 실행 + 평가 (이미 끝난 시퀀스는 건너뜀)
#
# 경로는 환경 변수로 바꾼다. 기본값은 우리가 실험한 WSL 경로다.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

: "${PY:=python}"                          # HybridSORT 가 돌아가는 파이썬
: "${EPY:=$PY}"                            # TrackEval 이 설치된 파이썬
: "${HYBRIDSORT:=/root/occ/HybridSORT}"    # 추적기 원본 코드 + DeepSORT ReID 가중치(pretrained/ckpt.t7)
: "${EVAL_CODE:=$HERE/../margin_signal}"   # eval_modes.py, paired_test.py (여러 프레임 재연결 PR 에 포함)
: "${OUT:=/root/occ/baselines}"            # 추적 결과와 평가 작업 폴더

# 데이터셋별 입력: 검출 캐시, 이미지, GT, seqmap, 비교할 우리 결과
: "${VAL_CACHE:=/root/occ/results/det_cache}"
: "${VAL_DATA:=/root/occ/data/val}"
: "${VAL_SEQMAP:=/root/occ/data/val_seqmap.txt}"
: "${VAL_OA:=/root/occ/results_ae/runs/A/oa_sort}"
: "${VAL_RG:=/root/occ/results_relink/runs/oa_relink_grave}"
: "${VAL_TRO:=/root/occ/online_tune/val/K5_W90_cost2}"
: "${SPORTS_CACHE:=/root/occ/curie/det_cache_sportsmot}"
: "${SPORTS_DATA:=/root/occ/curie/sportsmot/extract/val}"
: "${SPORTS_SEQMAP:=/root/occ/curie/sportsmot/val_seqmap.txt}"
: "${SPORTS_OA:=/root/occ/curie/sportsmot_runs/oa_sort}"
: "${SPORTS_RG:=/root/occ/curie/sportsmot_runs/oa_relink_grave}"
: "${SPORTS_TRO:=/root/occ/online_tune/sports/K5_W90_cost2}"

run() {  # split tracker [seqs]
  local split=$1 trk=$2 seqs=${3:-} cache img out
  if [[ $split == val ]]; then cache=$VAL_CACHE; img=$VAL_DATA; else cache=$SPORTS_CACHE; img=$SPORTS_DATA; fi
  out=$OUT/$split/$trk; [[ -n $seqs ]] && out=$OUT/smoke/$trk
  $PY -W ignore "$HERE/run_baselines.py" --repo "$HYBRIDSORT" --det_cache "$cache" --images "$img" \
      --out "$out" --tracker "$trk" ${seqs:+--seqs $seqs}
}

if [[ ${1:-} == smoke ]]; then
  for t in byte ocsort deepsort_bt; do run val $t dancetrack0004; wc -l "$OUT/smoke/$t/dancetrack0004.txt"; done
  exit 0
fi

mkdir -p "$OUT/logs"
# CPU 추적기는 병렬로, DeepSORT 는 GPU 하나로 순서대로 돌린다.
for sp in val sports; do
  run $sp byte   > "$OUT/logs/${sp}_byte.log" 2>&1 &
  run $sp ocsort > "$OUT/logs/${sp}_ocsort.log" 2>&1 &
done
run val deepsort_bt    > "$OUT/logs/val_deepsort_bt.log" 2>&1
run sports deepsort_bt > "$OUT/logs/sports_deepsort_bt.log" 2>&1
wait

ev() {  # split gt_root seqmap oa rgrave tro
  local sp=$1 gt=$2 sm=$3 oa=$4 rg=$5 tro=$6 w=$OUT/eval_$1
  (cd "$EVAL_CODE" && $EPY eval_modes.py --gt_root "$gt" --seqmap "$sm" --work "$w" --tracker \
      ByteTrack="$OUT/$sp/byte" OC-SORT="$OUT/$sp/ocsort" DeepSORT="$OUT/$sp/deepsort_bt" \
      OA-SORT="$oa" R-grave="$rg" TRO-SORT="$tro") | tee "$OUT/$sp/table.txt"
  (cd "$EVAL_CODE" && $EPY paired_test.py --work "$w" --base OA-SORT --cmp ByteTrack OC-SORT DeepSORT R-grave TRO-SORT \
      > "$OUT/$sp/paired_vs_oasort.log" 2>&1) || true
  $EPY "$HERE/deta.py" "$w"
}
ev val    "$VAL_DATA"    "$VAL_SEQMAP"    "$VAL_OA"    "$VAL_RG"    "$VAL_TRO"
ev sports "$SPORTS_DATA" "$SPORTS_SEQMAP" "$SPORTS_OA" "$SPORTS_RG" "$SPORTS_TRO"
echo ALL DONE
