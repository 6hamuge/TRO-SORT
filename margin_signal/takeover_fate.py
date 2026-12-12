"""takeover 사례의 '그 뒤'를 분해해 재연결로 고칠 수 있는 몫을 잰다.

takeover (switch_anatomy 정의): 트랙 t 의 GT 가 gp -> gn 으로 바뀐 프레임 fs 에
  gn 을 맡던 트랙 q 가 출력에 없음.
분해:
  gp_fate : fs 뒤 window 안에서 gp 를 처음 맡는 트랙 x
            t_back(t 가 돌아옴) / q(q 가 gp 로 나타남 = 늦은 맞바꿈) / newborn(fs-2 이후 처음 나온 트랙) /
            other(기존 트랙) / none(window 안에 아무도 안 맡음)
  q_fate  : q 가 fs 뒤 다시 출력되나, 되면 어느 GT 인가 (gn / gp / other / unmatched) , 안 되면 gone
  q_gap   : fs - q 의 마지막 출력 프레임
  oracle  : gp_fate=newborn 이고 q 가 gone 이면 "n <- t 라벨, t <- q 라벨" 교정으로 고칠 수 있는 틀린 프레임 수
  python takeover_fate.py --res RUN/oa_sort --margins RUN/margins --gt_root VAL --seqmap SEQMAP --thr thr.json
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
        ap.add_argument("--" + k, required=k not in ("out", "margins", "thr"))
    ap.add_argument("--window", type=int, default=90)
    a = ap.parse_args()
    thr = json.load(open(a.thr)) if a.thr else None
    W = a.window
    rows = []
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
        flagged = set()
        if thr and a.margins:
            margins = read_margins(os.path.join(a.margins, s + ".csv"))
            for f, sig, _ in frame_signals(frames, margins):
                for t, (om, im, _) in sig.items():
                    if om <= thr["out_margin"] or (np.isfinite(im) and im <= thr["int_margin"]):
                        flagged.add((t, f))
        first = {}
        last_seen = defaultdict(list)
        for f in sorted(frames):
            for t in frames[f]:
                first.setdefault(t, f)
                last_seen[t].append(f)
        by_track, by_gt = defaultdict(list), defaultdict(list)
        for (t, f), g in m.items():
            by_track[t].append((f, g))
            by_gt[g].append((f, t))
        for v in by_track.values():
            v.sort()
        for v in by_gt.values():
            v.sort()
        for t, seq in by_track.items():
            for k in range(1, len(seq)):
                (fp, gp), (fs, gn) = seq[k - 1], seq[k]
                if gp == gn:
                    continue
                prev = [tt for ff, tt in by_gt[gn] if ff < fs and tt != t]
                if not prev:
                    continue
                q = prev[-1]
                if fs in frames and q in frames[fs]:
                    continue                                   # takeover 만
                end = next((ff for ff, gg in seq[k:] if gg != gn), seq[-1][0] + 1)
                q_last = max([ff for ff in last_seen[q] if ff < fs], default=-1)
                q_next = min([ff for ff in last_seen[q] if ff > fs], default=None)
                if q_next is None:
                    q_fate = "gone"
                else:
                    g = m.get((q, q_next))
                    q_fate = "gn" if g == gn else "gp" if g == gp else "unmatched" if g is None else "other"
                gp_fate, x, fx = "none", None, None
                for ff, tt in by_gt.get(gp, []):
                    if fs <= ff <= fs + W:
                        x, fx = tt, ff
                        break
                if x is not None:
                    gp_fate = ("t_back" if x == t else "q" if x == q else
                               "newborn" if first[x] >= fs - 2 else "other")
                # 고칠 수 있는 틀린 프레임 (oracle): t 가 gn 에 붙은 기간 (q 라벨로 바꾸면 맞음)
                fixable = end - fs if q_fate == "gone" else min(end, q_next) - fs
                rows.append(dict(seq=s, t=t, q=q, fs=fs, dur=end - fs, q_gap=fs - q_last, q_fate=q_fate,
                                 gp_fate=gp_fate, gp_delay=(fx - fs) if fx is not None else -1,
                                 x_age=(fx - first[x]) if x is not None else -1, fixable=fixable,
                                 flag=any((t, ff) in flagged for ff in range(fs - 5, fs + 1))))
    n = len(rows)
    D = np.array([r["dur"] for r in rows])
    print("takeover n=%d  wrong frames=%d" % (n, D.sum()))
    rep = {"n": n, "wrong_frames": int(D.sum())}
    for key in ("q_fate", "gp_fate"):
        c = Counter(r[key] for r in rows)
        rep[key] = {}
        print("\n%s" % key)
        for v, cnt in c.most_common():
            d = np.array([r["dur"] for r in rows if r[key] == v])
            fl = np.mean([r["flag"] for r in rows if r[key] == v])
            rep[key][v] = {"n": cnt, "wrong_frames": int(d.sum()), "dur_p50": float(np.median(d)), "flag": float(fl)}
            print("  %-10s n=%4d (%4.1f%%)  wrongF=%6d (%4.1f%%)  p50=%4.0f  flag=%.2f" % (
                v, cnt, 100 * cnt / n, d.sum(), 100 * d.sum() / D.sum(), np.median(d), fl))
    cross = Counter((r["q_fate"], r["gp_fate"]) for r in rows)
    print("\nq_fate x gp_fate (n, wrongF)")
    rep["cross"] = {}
    for (qf, gf), cnt in cross.most_common():
        wf = sum(r["dur"] for r in rows if r["q_fate"] == qf and r["gp_fate"] == gf)
        rep["cross"]["%s|%s" % (qf, gf)] = {"n": cnt, "wrong_frames": wf}
        print("  q=%-9s gp=%-8s n=%4d  wrongF=%6d" % (qf, gf, cnt, wf))
    g = np.array([r["q_gap"] for r in rows])
    print("\nq_gap p10/p50/p90 = %s" % np.quantile(g, [.1, .5, .9]))
    nb = [r for r in rows if r["gp_fate"] == "newborn"]
    if nb:
        print("newborn gp_delay p50/p90 = %s" % np.quantile([r["gp_delay"] for r in nb], [.5, .9]))
    rep["q_gap_q"] = np.quantile(g, [.1, .5, .9]).tolist()
    if a.out:
        json.dump({"summary": rep, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
