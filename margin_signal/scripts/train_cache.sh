#!/usr/bin/env bash
# DanceTrack train 내려받기(검증) -> 압축 해제 -> YOLOX 검출 캐시 + OA-SORT(A) 출력 + 내부 마진 기록
# SSH와 무관하게 서버에서 실행. 다시 실행하면 끝난 단계는 건너뜀. 진행 상황: $C/logs/train_cache.status
set -uo pipefail
O=/root/occ; C=$O/curie; Z=$O/data/zips; T=$O/data/train
SNAP=$C/occflow_snapshot; CACHE=$C/det_cache_train; RUNS=$C/train_runs
HS=$O/HybridSORT; PY=$O/venv/bin/python
CK=$HS/pretrained/bytetrack_dance_model.pth.tar
EXP=$HS/exps/example/mot/yolox_dancetrack_val_hybrid_sort.py
ST=$C/logs/train_cache.status
mkdir -p $Z $T $C/logs $RUNS
st(){ echo "$(date '+%F %T') $*" | tee -a $ST; }

dl(){ local f=$1 sha=$2
  [ -f $Z/$f.ok ] && return 0
  st "download $f"
  curl -L --fail --retry 10 --retry-delay 5 -C - -o $Z/$f "https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/$f" || { st "FAIL download $f"; exit 1; }
  echo "$sha  $Z/$f" | sha256sum -c - >/dev/null || { st "FAIL sha256 $f"; rm -f $Z/$f; exit 1; }
  touch $Z/$f.ok; st "ok $f"; }
dl train1.zip 70a66f10d8d71df94d03059fc4f966cb719e61e8e7136d2886fd6345ed1ff6dd
dl train2.zip f676e8c6ac2a2d7566f1702d588311eafd4c90cc5416bb70f36a192d1e365af4

for f in train1 train2; do
  [ -f $Z/$f.unzipped ] && continue
  st "unzip $f"
  $PY -m zipfile -e $Z/$f.zip $Z/x_$f || { st "FAIL unzip $f"; exit 1; }
  touch $Z/$f.unzipped
done
find $Z/x_train1 $Z/x_train2 -maxdepth 3 -type d -name "dancetrack*" -exec mv -n {} $T/ \; 2>/dev/null
SEQS=$(ls $T | grep dancetrack | sort)
{ echo name; printf "%s\n" $SEQS; } > $O/data/train_seqmap.txt
st "train sequences: $(echo $SEQS | wc -w)"

# 팀원 코드는 실행 중 바뀌지 않도록 스냅샷 사용 (.git 제외)
[ -d $SNAP ] || { mkdir -p $SNAP && cp -r /mnt/c/Users/admin/yeonwoo/occflow/occflow /mnt/c/Users/admin/yeonwoo/occflow/tools $SNAP/; }

export PYTHONPATH=$HS MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLOX_DATADIR=$HS/datasets
for s in $SEQS; do
  if [ ! -f $RUNS/oa_sort/$s.txt ]; then
    st "detect+track $s"
    (cd $HS && $PY $SNAP/occflow/integration/run_oa_flow.py --repo $HS --code_dir $O/code_dir \
       --det_cache $CACHE --output $RUNS --sequence $s --modes oa_sort --frames $T/$s/img1 \
       --weights $CK --config $EXP --fp16 --no_debug) > $C/logs/train_$s.log 2>&1 || { st "FAIL $s"; continue; }
  fi
  if [ ! -f $RUNS/margins/$s.csv ]; then
    (cd $HS && $PY $C/log_internal_margin.py --repo $HS --code_dir $O/code_dir --det_cache $CACHE \
       --sequence $s --output $RUNS/margin_check) >> $C/logs/train_$s.log 2>&1 \
      && mkdir -p $RUNS/margins && mv $RUNS/margin_check/margins/$s.csv $RUNS/margins/ \
      && { cmp -s $RUNS/margin_check/oa_sort/$s.txt $RUNS/oa_sort/$s.txt || st "WARN margin run differs $s"; } \
      || st "FAIL margin $s"
  fi
done
rm -rf $RUNS/demo_tmp
st "DONE"
