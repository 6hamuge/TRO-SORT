"""트랙 측 ID 교환(H5-1 정의)을 유형별로 나누고, 틀린 ID가 얼마나 오래 이어지는지 잰다.

교환 = 트랙 t의 매칭 GT가 g_prev -> g_new 로 바뀐 프레임 s.
  q = s 직전에 g_new 를 맡고 있던 다른 트랙
  pair_swap : q 가 s 무렵(±10) g_prev 로 넘어감 (두 트랙이 맞바뀜)
  takeover  : q 가 s 에 출력에 없음 (q 가 끊긴 자리를 t 가 넘겨받음)
  steal     : q 가 살아 있는데 g_prev 가 아닌 곳으로 감 / 매칭 없음
  orphan    : g_new 를 맡던 트랙이 없었음
지속 = t 가 g_new 에 붙어 있는 프레임 수 (다음 변경 또는 트랙 끝까지)
  python switch_anatomy.py --res RUN/oa_sort --margins RUN/margins --gt_root VAL --seqmap SEQMAP --thr thr.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from agdc import frame_signals, gt_match, read_margins, read_mot, seqs_from


def main():
    ap = argparse.ArgumentParser()
    for k in ("res", "margins", "gt_root", "seqmap", "thr", "out"):
        ap.add_argument("--" + k, required=k != "out")
    a = ap.parse_args()
    thr = json.load(open(a.thr))
    cats = Counter()
    dur = defaultdict(list)
    caught = defaultdict(list)
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        margins = read_margins(os.path.join(a.margins, s + ".csv"))
        m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
        flagged = set()
        for f, sig, _ in frame_signals(frames, margins):
            for t, (om, im, _) in sig.items():
                if om <= thr["out_margin"] or (np.isfinite(im) and im <= thr["int_margin"]):
                    flagged.add((t, f))
        by_track = defaultdict(list)          # t -> [(f, g)]
        by_gt = defaultdict(list)             # g -> [(f, t)]
        for (t, f), g in m.items():
            by_track[t].append((f, g))
            by_gt[g].append((f, t))
        for v in by_track.values():
            v.sort()
        for v in by_gt.values():
            v.sort()
        gt_of = m
        for t, seq in by_track.items():
            for k in range(1, len(seq)):
                (fp, gp), (fs, gn) = seq[k - 1], seq[k]
                if gp == gn:
                    continue
                prev_owner = [tt for ff, tt in by_gt[gn] if ff < fs and tt != t]
                q = prev_owner[-1] if prev_owner else None
                if q is None:
                    c = "orphan"
                elif fs not in frames or q not in frames[fs]:
                    c = "takeover"
                elif any(gt_of.get((q, ff)) == gp for ff in range(fs - 10, fs + 11)):
                    c = "pair_swap"
                else:
                    c = "steal"
                end = next((ff for ff, gg in seq[k:] if gg != gn), seq[-1][0] + 1)
                cats[c] += 1
                dur[c].append(end - fs)
                caught[c].append(any((t, ff) in flagged for ff in range(fs - 5, fs + 1)))
    rep = {}
    tot = sum(cats.values())
    for c in sorted(cats, key=lambda x: -cats[x]):
        d = np.array(dur[c])
        rep[c] = {"n": cats[c], "share": cats[c] / tot, "wrong_frames_total": int(d.sum()),
                  "dur_mean": float(d.mean()), "dur_p50": float(np.median(d)), "dur_p90": float(np.quantile(d, 0.9)),
                  "flag_recall": float(np.mean(caught[c]))}
    all_d = sum(r["wrong_frames_total"] for r in rep.values())
    for r in rep.values():
        r["share_of_wrong_frames"] = r["wrong_frames_total"] / all_d
    print("%-10s %5s %6s %8s %7s %6s %6s %7s" % ("type", "n", "share", "wrongF%", "mean", "p50", "p90", "flagR"))
    for c, r in rep.items():
        print("%-10s %5d %6.1f %8.1f %7.1f %6.0f %6.0f %7.2f" % (c, r["n"], 100 * r["share"],
              100 * r["share_of_wrong_frames"], r["dur_mean"], r["dur_p50"], r["dur_p90"], r["flag_recall"]))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
