"""V2: 지연 tracklet 재연결 (near-online, 라벨만 바꿈).

새 ID t 가 태어나면(첫 프레임 b) K 프레임을 모은 뒤(b+K-1 시점) 결정한다. 후보 p 는
  - b-W <= p 의 마지막 출력 프레임 L_p <= b-1 이고, [b, b+K-1] 에 출력이 없는 ID
  - (--contact) L_p 에서 다른 박스와 IoU >= 0.1 로 겹쳐 있던 ID (뭉침 안에서 놓침)
  - p 의 현재 라벨이 [b, b+K-1] 에 다른 트랙으로 쓰이고 있지 않을 것
비용 (양방향, 키로 정규화): p 를 앞으로 외삽한 위치 vs t 의 첫 박스, t 를 뒤로 외삽한 위치 vs p 의 마지막 박스,
  둘의 평균 + lam * |log(키 비율)|. 외삽은 최대 cap 프레임.
1등 비용 <= max_cost 이고 2등과 차이 >= margin 이면 t 의 라벨을 p 의 라벨로 바꾼다(t 의 처음 K 프레임 포함 = K 프레임 출력 지연).
같은 프레임에 한 라벨이 두 트랙에 붙으면(옛 주인이 출력 공백 뒤 다시 나타남), 마지막으로 라벨을 받은 트랙이 라벨을 갖고
나머지는 그 프레임부터 새 라벨을 받는다(인과적: 충돌을 본 순간 처리).
추적기 상태는 바꾸지 않으므로, 출력 스트림을 인과적으로 재생하는 것과 온라인 모듈이 같다.

  python relink_delayed.py --res RES --seqmap SEQMAP --out OUT [--gt_root GT] --K 5 --W 30 --max_cost 1.0 --margin 0.2
max_cost < 0 이면 아무것도 바꾸지 않는다(입력과 바이트 단위로 같아야 함).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agdc import gt_match, iou, read_mot, seqs_from  # noqa: E402


def center_h(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), b[3] - b[1]


def vel(tr, fs):
    if len(fs) < 2:
        return np.zeros(2)
    c0, _ = center_h(tr[fs[0]])
    c1, _ = center_h(tr[fs[-1]])
    return (c1 - c0) / max(fs[-1] - fs[0], 1)


def cost(tp, tt, Lp, b, K, cap, lam, vel_len):
    fp = sorted(f for f in tp if f <= Lp)[-vel_len:]
    ft = sorted(f for f in tt if b <= f <= b + K - 1)
    cp, hp = center_h(tp[Lp])
    ct, ht = center_h(tt[b])
    gap = b - Lp
    fwd = cp + vel(tp, fp) * min(gap, cap)
    bwd = ct - vel(tt, ft) * min(gap, cap)
    hp = max(hp, 1e-6)
    d = (np.linalg.norm(fwd - ct) + np.linalg.norm(bwd - cp)) / 2 / hp
    return float(d + lam * abs(np.log(max(ht, 1e-6) / hp)))


def process(frames, a):
    tracks = defaultdict(dict)
    for f, cur in frames.items():
        for i, (bx, _) in cur.items():
            tracks[i][f] = bx
    first = {i: min(fs) for i, fs in tracks.items()}
    lab = {i: i for i in tracks}
    fsets = {i: set(fs) for i, fs in tracks.items()}
    owner = {}                                   # 라벨 -> 마지막으로 그 라벨을 받은 트랙
    decisions = []
    if a.max_cost < 0:
        return lab, owner, decisions

    def label_busy(L, f0, f1, excl):
        return any(i != excl and lab[i] == L and any(f in fsets[i] for f in range(f0, f1 + 1)) for i in tracks)

    for t in sorted(tracks, key=lambda i: first[i]):
        b = first[t]
        if b == min(frames):
            continue
        f1 = b + a.K - 1                          # 결정 시점
        cands = []
        for p in tracks:
            if p == t:
                continue
            seen = [f for f in tracks[p] if f <= f1]
            if not seen:
                continue
            Lp = max(f for f in seen if f < b) if any(f < b for f in seen) else None
            if Lp is None or b - Lp > a.W or any(b <= f <= f1 for f in seen):
                continue
            if a.contact:
                bp = tracks[p][Lp]
                if not any(iou(bp, ob) >= 0.1 for j, (ob, _) in frames[Lp].items() if j != p):
                    continue
            L = lab[p]
            if label_busy(L, b, f1, excl=t):
                continue
            cands.append((cost(tracks[p], tracks[t], Lp, b, a.K, a.cap, a.lam, a.vel_len), p, Lp))
        if not cands:
            continue
        cands.sort()
        c0, p, Lp = cands[0]
        gap2 = cands[1][0] - c0 if len(cands) > 1 else np.inf
        if c0 > a.max_cost or gap2 < a.margin:
            decisions.append(dict(t=t, p=p, b=b, Lp=Lp, cost=c0, linked=False))
            continue
        old = lab[t]
        for i in tracks:
            if lab[i] == old:
                lab[i] = lab[p]
        owner[lab[p]] = t
        decisions.append(dict(t=t, p=p, b=b, Lp=Lp, cost=c0, linked=True))
    return lab, owner, decisions


def main():
    ap = argparse.ArgumentParser()
    for k in ("res", "seqmap", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--gt_root", default=None, help="주면 재연결 정답률을 센다")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--max_cost", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--vel_len", type=int, default=5)
    ap.add_argument("--contact", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats = Counter()
    for s in seqs_from(a.seqmap):
        path = os.path.join(a.res, s + ".txt")
        frames = read_mot(path)
        lab, owner, decisions = process(frames, a)
        over_at = {}                          # id -> (시작 프레임, 새 라벨)
        over = {}
        nxt = (max(list(lab.values()) + list(lab)) + 1) if lab else 1
        for f in sorted(frames):
            by = defaultdict(list)
            for i in frames[f]:
                by[over.get(i, lab[i])].append(i)
            for L, ids in by.items():
                if len(ids) < 2:
                    continue
                keep = owner.get(L) if owner.get(L) in ids else min(ids)
                for i in ids:
                    if i != keep:
                        over[i] = nxt
                        over_at[i] = (f, nxt)
                        nxt += 1
        with open(path) as fi, open(os.path.join(a.out, s + ".txt"), "w") as fo:
            for line in fi:
                if not line.strip():
                    continue
                q = line.rstrip("\n").split(",")
                f, i = int(float(q[0])), int(float(q[1]))
                L = over_at[i][1] if i in over_at and f >= over_at[i][0] else lab[i]
                if L != i:
                    q[1] = str(L)
                fo.write(",".join(q) + "\n")
        stats["linked"] += sum(d["linked"] for d in decisions)
        stats["abstain"] += sum(not d["linked"] for d in decisions)
        stats["dedup"] += len(over_at)
        if a.gt_root:
            m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
            tracks = defaultdict(dict)
            for f, cur in frames.items():
                for i in cur:
                    tracks[i][f] = 1
            for d in decisions:
                gp = m.get((d["p"], d["Lp"]))
                gt_ = [m[(d["t"], f)] for f in sorted(tracks[d["t"]]) if (d["t"], f) in m][:a.K]
                gt_ = Counter(gt_).most_common(1)[0][0] if gt_ else None
                ok = "unk" if gp is None or gt_ is None else "ok" if gp == gt_ else "bad"
                stats[("linked_" if d["linked"] else "abstain_") + ok] += 1
    print(json.dumps(dict(stats)))
    json.dump(dict(stats), open(os.path.join(a.out, "relink_stats.json"), "w"))


if __name__ == "__main__":
    main()
