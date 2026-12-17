"""V2 의 엄밀한 스트리밍 구현: 프레임을 하나씩 받고, 프레임 g 는 시각 g+K-1 까지의 정보만으로 라벨을 확정해 내보낸다.

relink_delayed.py 는 시퀀스 전체를 읽고 계산하며, 중복 라벨의 '주인'을 최종 상태로 정해서 나중 프레임의 정보가 섞일 수 있다.
여기서는 아직 도착하지 않은 프레임에 접근할 수 없게 만들어 확인한다. 설정 이름과 비용은 relink_delayed.py 와 같다.
  python relink_stream.py --res RES --seqmap SEQMAP --out OUT [--max_cost -1 이면 입력 그대로]

기본값이 TRO-SORT 최종 설정입니다 (online, K=5, W=90, max_cost=2.0; README 표의 수치).
처음 실험한 Delayed 설정(9프레임 지연)은 --online 0 --K 10 --W 30 --max_cost 1.0 입니다.
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agdc import iou, read_mot, seqs_from  # noqa: E402
from relink_delayed import cost  # noqa: E402

NEW = 1_000_000                                  # 충돌 때 새로 주는 라벨 (원래 id 와 겹치지 않게)


class DelayedRelinker:
    def __init__(self, a):
        self.a = a
        self.boxes = defaultdict(dict)           # 지금까지 도착한 박스: id -> {프레임: 박스}
        self.frames = {}                         # 지금까지 도착한 프레임: f -> {id: 박스}
        self.lab, self.owner, self.birth = {}, {}, {}
        self.first_frame, self.nxt = None, NEW

    def push(self, f, cur):
        """프레임 f 의 출력 {id: 박스} 도착."""
        if self.first_frame is None:
            self.first_frame = f
        self.frames[f] = cur
        for i, b in cur.items():
            if i not in self.birth:
                self.birth[i], self.lab[i] = f, i
            self.boxes[i][f] = b

    def decide(self, g):
        """프레임 g 에서 태어난 ID 를 이을지 정한다. push 된 프레임(<= g+K-1)만 본다."""
        if self.a.max_cost >= 0 and g != self.first_frame:
            for t in [i for i in self.frames.get(g, {}) if self.birth[i] == g]:
                self._decide(t, g)

    def emit(self, g):
        """프레임 g 의 라벨을 확정해 내보낸다."""
        cur = self.frames.get(g, {})
        by = defaultdict(list)
        for i in cur:
            by[self.lab[i]].append(i)
        for L, ids in by.items():
            if len(ids) > 1:
                keep = self.owner.get(L) if self.owner.get(L) in ids else min(ids)
                for i in ids:
                    if i != keep:
                        self.lab[i] = self.nxt
                        self.nxt += 1
        return {i: self.lab[i] for i in cur}

    def _decide(self, t, b):
        a, f1 = self.a, b + self.a.K - 1
        assert max(self.frames) <= f1            # 미래 프레임이 없는지 확인
        window = [x for x in range(b, f1 + 1) if x in self.frames]
        active = {i for x in window for i in self.frames[x]}
        busy = {self.lab[i] for i in active if i != t}
        cands = []
        for p, bx in self.boxes.items():
            if p == t or p in active:
                continue
            Lp = max(bx)
            if Lp >= b or b - Lp > a.W or self.lab[p] in busy:
                continue
            if a.contact and not any(iou(bx[Lp], o) >= 0.1 for j, o in self.frames[Lp].items() if j != p):
                continue
            cands.append((cost(bx, self.boxes[t], Lp, b, a.K, a.cap, a.lam, a.vel_len), p))
        if not cands:
            return
        cands.sort()
        gap2 = cands[1][0] - cands[0][0] if len(cands) > 1 else np.inf
        if cands[0][0] > a.max_cost or gap2 < a.margin:
            return
        self.lab[t] = self.lab[cands[0][1]]
        self.owner[self.lab[t]] = t


def run(frames, a):
    r, out = DelayedRelinker(a), {}
    lo, hi = min(frames), max(frames)
    for f in range(lo, hi + a.K):                # 끝난 뒤 K-1 프레임은 버퍼 비우기
        if f <= hi:
            r.push(f, {i: b for i, (b, _) in frames.get(f, {}).items()})
        g = f - a.K + 1
        if lo <= g <= hi:
            r.decide(g)
            if not a.online:
                out[g] = r.emit(g)
        if a.online and f <= hi:                 # 지연 없음: 이미 내보낸 프레임은 고치지 않고, 지금부터 옛 ID 를 쓴다
            out[f] = r.emit(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("res", "seqmap", "out"):
        ap.add_argument("--" + k, required=True)
    for k, t, d in (("K", int, 5), ("W", int, 90), ("max_cost", float, 2.0), ("margin", float, 0.5),
                    ("lam", float, 1.0), ("cap", int, 10), ("vel_len", int, 5), ("contact", int, 0), ("online", int, 1)):
        ap.add_argument("--" + k, type=t, default=d)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in seqs_from(a.seqmap):
        path = os.path.join(a.res, s + ".txt")
        lab = run(read_mot(path), a)
        with open(path) as fi, open(os.path.join(a.out, s + ".txt"), "w") as fo:
            for line in fi:
                if not line.strip():
                    continue
                q = line.rstrip("\n").split(",")
                i = int(float(q[1]))
                L = lab[int(float(q[0]))][i]
                if L != i:
                    q[1] = str(L)
                fo.write(",".join(q) + "\n")


if __name__ == "__main__":
    main()
