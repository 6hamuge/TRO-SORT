"""재등장 트리거 점검: 사라졌던 트랙 q 가 다시 나타날 때, q 가 사라진 자리를 넘겨받은 트랙 t 와
ID 가 맞바뀌었는지(사라짐을 낀 맞바꿈) GT 없이 판단할 수 있는가.

이벤트 (GT 없이, 인과적):
  q 가 프레임 r 에 다시 출력됨, 직전 출력 프레임 q_last, gap = r - q_last (2..max_gap)
  t = q 가 사라진 직후 프레임(q_last+1)에 q 의 마지막 박스와 가장 많이 겹친 다른 트랙 (IoU >= take_iou)
      그리고 q_last 에 t 와 q 가 이미 접촉 중 (IoU >= contact_iou) 이었을 것
  판단은 r + k - 1 (두 트랙 모두 k 프레임 관측 뒤)
증거 (낮을수록 그 가설에 맞음):
  junction : t 가 q_last+1.. 에 낸 박스가 t 의 과거(snap_t) 와 q 의 과거(snap_q) 중 어디에 이어지나
             J = link(snap_q, t_post) - link(snap_t, t_post)   (>0 이면 keep 쪽, <0 이면 swap 쪽)
  gap      : q 의 재등장 박스가 snap_q / snap_t 중 어디에 이어지나 (공백 외삽, 지평 vel_cap 까지)
             G = link(snap_t, q_post) - link(snap_q, q_post)
  score_swap = -(J) - (G)  등
GT 라벨: q 가 사라지기 전 GT=g_q, t 의 q_last 시점 GT=g_t
  swap: r 뒤 q 가 g_t, t 가 g_q  / keep: q 가 g_q, t 가 g_t / other
  python reappear_check.py --res RUN/oa_sort --gt_root VAL --seqmap SEQMAP --out reappear_val.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from agdc import Params, gt_match, iou, link_cost, read_mot, seqs_from


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    x = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(x)) + 1.0
    # 동점 평균 순위
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    s = np.bincount(inv, weights=r)
    r = (s / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def events_for_seq(frames, p, a):
    hist = defaultdict(dict)
    order = sorted(frames)
    for f in order:
        for t, (b, _) in frames[f].items():
            hist[t][f] = b
    evs = []
    for q, h in hist.items():
        fs = sorted(h)
        for i in range(1, len(fs)):
            q_last, r = fs[i - 1], fs[i]
            gap = r - q_last
            if gap < 2 or gap > a.max_gap:
                continue
            f1 = q_last + 1
            if f1 not in frames or q_last not in frames:
                continue
            qb = h[q_last]
            best, t = 0.0, None
            for o, (ob, _) in frames[f1].items():
                if o != q:
                    v = iou(qb, ob)
                    if v > best:
                        best, t = v, o
            if t is None or best < a.take_iou or q_last not in hist[t]:
                continue
            if iou(hist[t][q_last], qb) < a.contact_iou:
                continue
            snap_q = {x: h[x] for x in fs[:i][-p.hist_len:]}
            snap_t = {x: hist[t][x] for x in sorted(x for x in hist[t] if x <= q_last)[-p.hist_len:]}
            if len(snap_q) < 3 or len(snap_t) < 3:
                continue
            t_post = {x: hist[t][x] for x in range(f1, f1 + a.k) if x in hist[t]}
            q_post = {x: h[x] for x in range(r, r + a.k) if x in h}
            t_now = {x: hist[t][x] for x in range(r, r + a.k) if x in hist[t]}
            if len(t_post) < 1 or len(q_post) < 1:
                continue
            J = link_cost(snap_q, t_post, p) - link_cost(snap_t, t_post, p)
            G = link_cost(snap_t, q_post, p) - link_cost(snap_q, q_post, p)
            G2 = (link_cost(snap_q, t_now, p) - link_cost(snap_t, t_now, p)) if t_now else 0.0
            evs.append(dict(q=q, t=t, q_last=q_last, r=r, gap=gap, take=best, J=J, G=G, G2=G2,
                            t_alive_r=bool(t_now)))
    return evs


def label(ev, m):
    g_q, g_t = m.get((ev["q"], ev["q_last"])), m.get((ev["t"], ev["q_last"]))
    if g_q is None or g_t is None or g_q == g_t:
        return "unk"
    a = [m.get((ev["q"], x)) for x in range(ev["r"], ev["r"] + 5)]
    b = [m.get((ev["t"], x)) for x in range(ev["r"], ev["r"] + 5)]
    a = Counter(x for x in a if x is not None).most_common(1)
    b = Counter(x for x in b if x is not None).most_common(1)
    qa = a[0][0] if a else None
    tb = b[0][0] if b else None
    if qa == g_t and tb in (g_q, None):
        return "swap"
    if qa == g_q and tb in (g_t, None):
        return "keep"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--gt_root", required=True)
    ap.add_argument("--seqmap", required=True); ap.add_argument("--out")
    ap.add_argument("--max_gap", type=int, default=60)
    ap.add_argument("--take_iou", type=float, default=0.3)
    ap.add_argument("--contact_iou", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    p = Params()
    rows = []
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
        for ev in events_for_seq(frames, p, a):
            ev["seq"] = s
            ev["y"] = label(ev, m)
            rows.append(ev)
    c = Counter(r["y"] for r in rows)
    print("events %d  labels %s" % (len(rows), dict(c)))
    pos = [r for r in rows if r["y"] == "swap"]
    neg = [r for r in rows if r["y"] == "keep"]
    rep = {"n": len(rows), "labels": dict(c), "auroc": {}}
    feats = {"-J (junction)": lambda r: -r["J"], "-G (gap)": lambda r: -r["G"], "-G2": lambda r: -r["G2"],
             "-(J+G)": lambda r: -(r["J"] + r["G"]), "-(J+G+G2)": lambda r: -(r["J"] + r["G"] + r["G2"]),
             "gap": lambda r: r["gap"], "take_iou": lambda r: r["take"]}
    for n, fn in feats.items():
        v = auroc(np.array([fn(r) for r in pos]), np.array([fn(r) for r in neg]))
        rep["auroc"][n] = v
        print("AUROC swap-vs-keep %-14s %.3f" % (n, v))
    # 정밀도: score 상위 컷
    sc = np.array([-(r["J"] + r["G"]) for r in rows])
    y = np.array([r["y"] for r in rows])
    rep["prec"] = []
    for thr in (0.0, 0.2, 0.5, 1.0, 1.5, 2.0):
        sel = sc > thr
        k = int(sel.sum())
        cnt = Counter(y[sel])
        rep["prec"].append(dict(thr=thr, n=k, **cnt))
        print("score>%.1f  n=%4d  swap=%d keep=%d other=%d unk=%d" % (thr, k, cnt["swap"], cnt["keep"],
                                                                       cnt["other"], cnt["unk"]))
    gp = np.array([r["gap"] for r in pos])
    if len(gp):
        print("true-swap gap p10/p50/p90 = %s" % np.quantile(gp, [.1, .5, .9]))
    if a.out:
        json.dump({"summary": rep, "rows": rows}, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
