"""오라클 (c)/(c'): 뭉침에서 놓친 멤버로 다시 잇기 (추적기 출력을 사후에 고쳐서 평가).

(c)  상한: 3명 이상 겹침 참여에 귀속된 '끊긴 뒤 새 ID'(kind=newid, 새 ID가 그 프레임에 처음 등장) 오류만,
     새 트랙 전체를 GT상 이전 ID(prev_pred)로 바꿔 붙인다. 이전 ID가 새 트랙 수명 동안 출력에 다시 나오면 건너뜀.
(c') 선택 정확도: 같은 사건에서 GT 없이 '놓친 트랙 후보'를 모으고 선택 규칙별 정확도를 잰다.
     후보 = 새 트랙 첫 프레임 f 에 출력에 없고, [f - memory, f) 안에 마지막으로 보였고,
            마지막 박스가 그때 다른 트랙과 겹쳐 있었던(IoU >= contact_iou) 트랙.  (=뭉침 안에서 놓친 트랙)
     규칙: random(1/k 기대값), motion(등속 예측 위치와의 거리 / 높이), height(|log 높이비|), motion+height.
(c') 실제 적용: GT 를 쓰지 않고 출력의 '모든' 새 트랙에 motion+height 규칙을 적용한다.
     확신 조건(1등 비용 <= max_cost, 2등과의 차이 >= margin)을 넘을 때만 잇는다.
     이전 ID 가 새 트랙 수명 동안 다시 나오면 잇지 않는다.

  python tools/oracle_relink.py --gt_root VAL --res A_RESULT_DIR --events A_events.csv \
      --participations oa_sort_participations.csv --out OUT
결과: OUT/<variant>/data/<seq>.txt (TrackEval 입력), OUT/oracle_relink.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occflow.geometry import iou_matrix  # noqa: E402
from occflow.io_utils import find_result_file, list_sequences, read_mot_txt  # noqa: E402


def load_tracks(arr):
    """-> {tid: {frame: tlbr}}, {frame: {tid: tlbr}}"""
    tr, fr = defaultdict(dict), defaultdict(dict)
    for r in arr:
        f, t = int(r[0]), int(r[1])
        b = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]])
        tr[t][f] = b
        fr[f][t] = b
    return tr, fr


def write_mot(path, arr, relabel):
    """relabel: {old_id: new_id}"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in arr:
            t = relabel.get(int(r[1]), int(r[1]))
            f.write("%d,%d,%.4f,%.4f,%.4f,%.4f,1,-1,-1,-1\n" % (int(r[0]), t, r[2], r[3], r[4], r[5]))


class Groups:
    """union-find: 이어 붙인 트랙 묶음. 같은 프레임에 두 트랙이 있는 묶음은 만들지 않는다."""
    def __init__(self, tr):
        self.parent = {t: t for t in tr}
        self.frames = {t: set(fs) for t, fs in tr.items()}

    def find(self, t):
        while self.parent[t] != t:
            self.parent[t] = self.parent[self.parent[t]]
            t = self.parent[t]
        return t

    def join(self, new, old):
        """new 묶음을 old 묶음 ID 로. 겹치는 프레임이 있으면 False."""
        rn, ro = self.find(new), self.find(old)
        if rn == ro or self.frames[rn] & self.frames[ro]:
            return False
        self.parent[rn] = ro
        self.frames[ro] |= self.frames.pop(rn)
        return True

    def relabel(self):
        return {t: self.find(t) for t in self.parent if self.find(t) != t}


def candidates(new_id, f, tr, fr, a):
    out = []
    for t, frames in tr.items():
        if t == new_id or f in frames:
            continue
        last = max((x for x in frames if x < f), default=None)
        if last is None or f - last > a.memory:
            continue
        if any(x > f for x in frames) and any(x in tr[new_id] for x in frames if x >= f):
            continue                                    # 새 트랙 수명 중 다시 나타남 -> 잇기 불가
        lb = frames[last]
        others = [b for o, b in fr[last].items() if o != t]
        if not others or iou_matrix(lb[None], np.stack(others))[0].max() < a.contact_iou:
            continue                                    # 뭉침 안에서 놓친 트랙만
        out.append((t, last))
    return out


def costs(cands, new_box, f, tr, a):
    res = []
    nh = new_box[3] - new_box[1]
    ncx, ncy = (new_box[0] + new_box[2]) / 2, (new_box[1] + new_box[3]) / 2
    for t, last in cands:
        fs = sorted(x for x in tr[t] if x <= last)[-a.vel_len:]
        c = np.array([[(tr[t][x][0] + tr[t][x][2]) / 2, (tr[t][x][1] + tr[t][x][3]) / 2] for x in fs])
        h = tr[t][last][3] - tr[t][last][1]
        if len(fs) >= 2:
            v = (c[-1] - c[0]) / max(fs[-1] - fs[0], 1)
        else:
            v = np.zeros(2)
        p = c[-1] + v * min(f - last, a.max_extrap)
        motion = float(np.hypot(ncx - p[0], ncy - p[1]) / max(h, 1e-6))
        height = float(abs(np.log(max(nh, 1e-6) / max(h, 1e-6))))
        res.append(dict(tid=t, motion=motion, height=height, mh=motion + a.lam * height))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--res", required=True, help="실험 A 결과 폴더 (<seq>.txt)")
    ap.add_argument("--events", required=True, help="실험 A 의 analyze_failures *_events.csv")
    ap.add_argument("--participations", required=True, help="stage0_overlap 의 *_participations.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attr_k", type=int, default=30)
    ap.add_argument("--memory", type=int, default=60)
    ap.add_argument("--contact_iou", type=float, default=0.1)
    ap.add_argument("--vel_len", type=int, default=5)
    ap.add_argument("--max_extrap", type=int, default=10)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--max_cost", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.2)
    a = ap.parse_args()

    seqs = list_sequences(a.gt_root)
    parts = defaultdict(list)
    with open(a.participations, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parts[(r["seq"], int(r["gt_id"]))].append((int(r["start"]), int(r["end"]), int(r["n_people"])))
    events = defaultdict(list)
    with open(a.events, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            events[r["seq"]].append(r)

    def in_group(seq, gt, frame):
        c = [p for p in parts.get((seq, gt), ()) if p[0] <= frame <= p[1] + a.attr_k]
        return bool(c) and max(c, key=lambda p: p[0])[2] >= 3

    acc = defaultdict(lambda: [0, 0])          # rule -> [correct, total]
    rand_expect = 0.0
    stats = defaultdict(int)
    for s in seqs:
        arr = read_mot_txt(find_result_file(a.res, s))
        tr, fr = load_tracks(arr)
        g_c, g_real = Groups(tr), Groups(tr)
        # ---- (c) 상한 + (c') 선택 정확도: GT 로 고른 사건
        for e in events[s]:
            if e["kind"] != "newid" or e["new_pred_first_frame"] != e["frame"]:
                continue
            gt, f, new, prev = int(e["gt_id"]), int(e["frame"]), int(e["new_pred"]), int(e["prev_pred"])
            if not in_group(s, gt, f):
                continue
            stats["events_3plus_newid"] += 1
            if prev in tr and g_c.join(new, prev):
                stats["c_relinked"] += 1
            else:
                stats["c_skip_conflict"] += 1
            cands = candidates(new, f, tr, fr, a)
            ids = [t for t, _ in cands]
            if prev not in ids:
                stats["cprime_correct_not_in_candidates"] += 1
                continue
            stats["cprime_evaluable"] += 1
            stats["cprime_cands_sum"] += len(ids)
            rand_expect += 1.0 / len(ids)
            cs = costs(cands, tr[new][f], f, tr, a)
            for rule in ("motion", "height", "mh"):
                best = min(cs, key=lambda x: x[rule])["tid"]
                acc[rule][0] += int(best == prev)
                acc[rule][1] += 1
        # ---- (c') 실제 적용: 모든 새 트랙
        used = set()
        for new in sorted(tr, key=lambda t: min(tr[t])):
            f = min(tr[new])
            if f == min(fr):                          # 시퀀스 첫 프레임 트랙은 제외
                continue
            stats["real_newborn"] += 1
            cands = [(t, l) for t, l in candidates(new, f, tr, fr, a) if t not in used]
            if not cands:
                continue
            cs = sorted(costs(cands, tr[new][f], f, tr, a), key=lambda x: x["mh"])
            gap = cs[1]["mh"] - cs[0]["mh"] if len(cs) > 1 else np.inf
            if cs[0]["mh"] > a.max_cost or gap < a.margin:
                stats["real_abstain"] += 1
                continue
            old = cs[0]["tid"]
            if not g_real.join(new, old):
                stats["real_conflict"] += 1
                continue
            used.add(old)
            stats["real_relinked"] += 1
        write_mot(os.path.join(a.out, "A", "data", s + ".txt"), arr, {})
        write_mot(os.path.join(a.out, "c_oracle", "data", s + ".txt"), arr, g_c.relabel())
        write_mot(os.path.join(a.out, "c_real", "data", s + ".txt"), arr, g_real.relabel())

    n = stats["cprime_evaluable"]
    report = dict(params=vars(a), stats=dict(stats),
                  cprime_accuracy={r: (c / t if t else None) for r, (c, t) in acc.items()},
                  cprime_random_expected=(rand_expect / n if n else None),
                  cprime_mean_candidates=(stats["cprime_cands_sum"] / n if n else None))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "oracle_relink.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: report[k] for k in ("stats", "cprime_accuracy", "cprime_random_expected",
                                              "cprime_mean_candidates")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
