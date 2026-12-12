"""재등장 맞바꿈 교정 (RSC): reappear_check 의 이벤트에 점수 -(J+G+G2) > thr 이면 q, t 의 ID 라벨을 맞바꾼다.
라벨만 바꾸므로 추적기 상태는 그대로 -> 온라인 모듈과 출력 스트림 인과 재생이 같다.
  online : 판단 프레임 d = r + k - 1 부터 교환
  retro  : q 가 사라진 직후(q_last+1)부터 소급 (t 가 공백 동안 맡던 사람 = q 의 사람). 지연 <= gap + k
  python reappear_swap.py --res RUN/oa_sort --seqmap SEQMAP --out OUT --thr 0.5 --mode retro [--gt_root VAL]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from agdc import Params, gt_match, read_mot, seqs_from, write_mot
from reappear_check import events_for_seq, label


def score(ev, use):
    return -sum(ev[k] for k in use)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--seqmap", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--gt_root")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--mode", choices=["online", "retro"], default="retro")
    ap.add_argument("--feats", default="J,G,G2")
    ap.add_argument("--max_gap", type=int, default=60)
    ap.add_argument("--take_iou", type=float, default=0.3)
    ap.add_argument("--contact_iou", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--oracle", action="store_true", help="점수 대신 GT 라벨 swap 인 이벤트만 교환 (상한)")
    a = ap.parse_args()
    p = Params()
    use = a.feats.split(",")
    os.makedirs(a.out, exist_ok=True)
    stats = Counter()
    log = []
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt")) if a.gt_root else None
        evs = [e for e in events_for_seq(frames, p, a)
               if (label(e, m) == "swap" if a.oracle else score(e, use) > a.thr)]
        for e in evs:
            e["d"] = e["r"] + a.k - 1
        evs.sort(key=lambda e: (e["d"], e["q"]))
        last_touch = {}
        sched = {}                                     # 시작 프레임 -> [(q, t)]
        for e in evs:
            q, t = e["q"], e["t"]
            if max(last_touch.get(q, -1), last_touch.get(t, -1)) > e["q_last"]:
                stats["skip_overlap"] += 1
                continue
            start = e["q_last"] + 1 if a.mode == "retro" else e["d"]
            sched.setdefault(start, []).append((q, t))
            last_touch[q] = last_touch[t] = e["d"]
            stats["swap"] += 1
            if m is not None:
                y = label(e, m)
                stats["y_" + y] += 1
                e["y"] = y
            e["seq"] = s
            log.append(e)
        # 라벨 = raw id 의 순열. 프레임 순서대로 지나가며 예약된 시점에 두 라벨을 맞바꾼다.
        lab = {}
        rows_out = {}
        for f in sorted(set(frames) | set(sched)):
            for q, t in sched.get(f, []):
                lab[q], lab[t] = lab.get(t, t), lab.get(q, q)
            if f in frames:
                rows_out[f] = {x: lab.get(x, x) for x in frames[f]}
        for f, r in rows_out.items():
            if len(set(r.values())) != len(r):
                raise RuntimeError(f"{s} frame {f}: duplicate labels")
        write_mot(os.path.join(a.out, s + ".txt"), frames, rows_out)
    print(dict(stats))
    json.dump({"stats": dict(stats), "events": log}, open(os.path.join(a.out, "_rsc_log.json"), "w"),
              indent=1, default=float)


if __name__ == "__main__":
    main()
