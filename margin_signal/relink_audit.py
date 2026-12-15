"""재연결 헤드룸 감사: 출력에서 새로 생긴 ID 전부를 GT로 분류하고, 범주별 '완벽 재연결' 상한 출력을 만든다.

새 ID t (첫 프레임 b)의 GT g = 처음 K개 매칭 프레임의 다수결. 범주:
  no_gt        : t 가 GT 와 거의 안 맞음 (오검출 등)
  first        : b 이전에 g 를 따라간 다른 ID 가 없음 (처음 등장 / 한 번도 추적 안 됨) -> 이을 옛 ID 없음
  taken        : g 를 마지막으로 따라간 ID p 가 b 시점에도 출력에 살아 있음 (다른 사람을 따라감) -> 라벨 교체로 못 고침
  p_elsewhere  : p 가 끝나기 전에 다른 사람으로 넘어감 (p 의 마지막 GT != g)
  gap30 / gap60 / gap60p : p 가 g 위에서 끝났고, 공백 b - L_p 가 <=30 / 31-60 / >60
                (+ _c / _nc : p 의 마지막 프레임에서 다른 박스와 IoU >= 0.1 접촉 여부)
상한: 선택한 범주의 t 를 p 의 (최종) 라벨로 바꾼 출력. 같은 라벨이 겹치는 프레임이 생기면 바꾸지 않는다.
출력에서 공백 > 30 인 ID(묘지 재연결 흔적)는 공백 앞뒤 GT 로 맞음/틀림을 센다.

  python relink_audit.py --res RES --gt_root VAL --seqmap SEQMAP --out OUTDIR [--sets gap60,gap60+gap60p,...]
결과: OUTDIR/audit.json, OUTDIR/<set>/<seq>.txt
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agdc import gt_match, iou, read_mot, seqs_from  # noqa: E402

K = 5
DEFAULT_SETS = "gap30,gap60,gap60p,gap60_c,gap60_nc,gap30+gap60+gap60p"


def classify(frames, m):
    tracks = defaultdict(dict)
    for f, cur in frames.items():
        for i, (b, _) in cur.items():
            tracks[i][f] = b
    first = {i: min(fs) for i, fs in tracks.items()}
    last = {i: max(fs) for i, fs in tracks.items()}
    cover = defaultdict(list)                       # g -> [(f, id)]
    for (i, f), g in m.items():
        cover[g].append((f, i))
    for g in cover:
        cover[g].sort()
    events = []
    for t in sorted(tracks, key=lambda i: first[i]):
        b = first[t]
        gs = [m[(t, f)] for f in sorted(tracks[t]) if (t, f) in m][:K]
        n_frames = sum(1 for f in tracks[t] if (t, f) in m)
        if len(gs) < 2:
            events.append(dict(t=t, b=b, cat="no_gt", frames=len(tracks[t])))
            continue
        g = Counter(gs).most_common(1)[0][0]
        g_frames = sum(1 for f in tracks[t] if m.get((t, f)) == g)
        prev = [(f, i) for f, i in cover[g] if f < b and i != t]
        ev = dict(t=t, b=b, g=g, g_frames=g_frames, frames=n_frames)
        if not prev:
            ev["cat"] = "first"
        else:
            p = prev[-1][1]
            ev["p"] = p
            if last[p] >= b:
                ev["cat"] = "taken"
            elif m.get((p, last[p])) != g:
                ev["cat"] = "p_elsewhere"
            else:
                gap = b - last[p]
                bp = tracks[p][last[p]]
                touch = any(iou(bp, ob) >= 0.1 for j, (ob, _) in frames[last[p]].items() if j != p)
                base = "gap30" if gap <= 30 else "gap60" if gap <= 60 else "gap60p"
                ev.update(cat=base, gap=gap, contact=bool(touch))
        events.append(ev)
    # 출력 안의 긴 공백 (> 30): 묘지 재연결 흔적
    relinks = Counter()
    for i, fs in tracks.items():
        fs = sorted(fs)
        for a, c in zip(fs, fs[1:]):
            if c - a > 30:
                before = m.get((i, a))
                after = [m[(i, f)] for f in fs if f >= c and (i, f) in m][:K]
                aft = Counter(after).most_common(1)[0][0] if after else None
                relinks["unknown" if before is None or aft is None else "correct" if before == aft else "wrong"] += 1
    return tracks, events, relinks


def in_set(ev, cats):
    c = ev["cat"]
    if c not in ("gap30", "gap60", "gap60p"):
        return False
    tag = c + ("_c" if ev["contact"] else "_nc")
    return c in cats or tag in cats


def relabel(path, tracks, events, cats, out_path):
    lab = {i: i for i in tracks}
    span = defaultdict(set)
    for i, fs in tracks.items():
        span[i] |= set(fs)
    for ev in events:                               # 태어난 순서
        if not in_set(ev, cats):
            continue
        t, tgt = ev["t"], lab[ev["p"]]
        if span[tgt] & set(tracks[t]):
            continue
        old = lab[t]
        for i in lab:
            if lab[i] == old:
                lab[i] = tgt
        span[tgt] |= span.pop(old, set())
    with open(path) as fi, open(out_path, "w") as fo:
        for line in fi:
            if not line.strip():
                continue
            p = line.rstrip("\n").split(",")
            p[1] = str(lab[int(float(p[1]))])
            fo.write(",".join(p) + "\n")


def main():
    ap = argparse.ArgumentParser()
    for k in ("res", "gt_root", "seqmap", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--sets", default=DEFAULT_SETS)
    a = ap.parse_args()
    sets = [s for s in a.sets.split(",") if s]
    agg = defaultdict(Counter)
    relinks = Counter()
    for s in seqs_from(a.seqmap):
        path = os.path.join(a.res, s + ".txt")
        frames = read_mot(path)
        m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
        tracks, events, rl = classify(frames, m)
        relinks.update(rl)
        for ev in events:
            c = ev["cat"]
            keys = [c] + ([c + ("_c" if ev["contact"] else "_nc")] if "contact" in ev else [])
            for k in keys:
                agg[k]["n"] += 1
                agg[k]["g_frames"] += ev.get("g_frames", 0)
        for st in sets:
            d = os.path.join(a.out, st)
            os.makedirs(d, exist_ok=True)
            relabel(path, tracks, events, set(st.split("+")), os.path.join(d, s + ".txt"))
    rep = {"categories": {k: dict(v) for k, v in sorted(agg.items())}, "long_gap_relinks": dict(relinks)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "audit.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
