#!/usr/bin/env bash
# SportsMOT val.tar (공식 MCG-NJU Hugging Face) 다운로드 -> 크기 확인 -> 압축 해제
set -uo pipefail
D=/root/occ/curie/sportsmot; ST=/root/occ/curie/logs/sportsmot_get.status; mkdir -p $D
st(){ echo "$(date '+%F %T') $*" >> $ST; }
URL=https://huggingface.co/datasets/MCG-NJU/SportsMOT/resolve/main/dataset/val.tar
st "download start"
for i in 1 2 3 4 5; do
  curl -sSL -C - --retry 5 -o $D/val.tar "$URL" && break
  st "retry $i"; sleep 20
done
sz=$(stat -c %s $D/val.tar 2>/dev/null || echo 0); st "downloaded size=$sz (expected 6592876544)"
[ "$sz" = 6592876544 ] || { st "FAIL size"; exit 1; }
mkdir -p $D/extract && tar -xf $D/val.tar -C $D/extract && st "extracted" || { st "FAIL extract"; exit 1; }
st "DONE"
