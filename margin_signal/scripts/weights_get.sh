#!/usr/bin/env bash
# YOLOX-X SportsMOT (train 전용, MixSort 유래) 가중치: DiffMOT GitHub release v1.0 의 SportsMOT_yolox_x.tar
set -uo pipefail
C=/root/occ/curie; ST=$C/logs/weights_get.status; mkdir -p $C/weights
echo "$(date '+%F %T') start github" >> $ST
curl -sSL --retry 5 -C - -o $C/weights/yolox_x_sports_train.pth.tar https://github.com/Kroery/DiffMOT/releases/download/v1.0/SportsMOT_yolox_x.tar
sz=$(stat -c %s $C/weights/yolox_x_sports_train.pth.tar 2>/dev/null || echo 0)
[ "$sz" = 792835795 ] && echo "$(date '+%F %T') DONE size=$sz" >> $ST || echo "$(date '+%F %T') FAIL size=$sz" >> $ST
