"""AGDC: 애매함 게이트 + 지연 확정 ID 교환 (OA-SORT 출력 위에서 인과적으로 재생).

두 라이브 트랙의 ID 라벨만 맞바꾸고 칼만 상태는 박스를 따라가게 두면 추적기 내부는 바뀌지 않는다.
그래서 추적기 안의 온라인 모듈과 "출력 스트림에 인과적으로 라벨 교환을 적용"하는 것은 같다.
프레임 f의 판단에는 f까지의 출력과 내부 마진(margins CSV)만 쓴다.

  python agdc.py calibrate --res RUN/oa_sort --margins RUN/margins --seqmap SEQMAP --rate 0.025 --out thr.json
  python agdc.py run --res ... --margins ... --seqmap ... --thr thr.json --out OUT [--gt_root VAL] [--set k=v ...]
결과: OUT/<name>/<seq>.txt (MOT), OUT/<name>_events.csv, OUT/<name>_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, fields

import numpy as np

# ------------------------------------------------------------------ io


def read_mot(path):
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    frames = defaultdict(dict)                      # f -> {raw_id: (tlbr, raw_row)}
    for r in rows:
        f, i = int(r[0]), int(r[1])
        x, y, w, h = r[2:6]
        frames[f][i] = (np.array([x, y, x + w, y + h]), r)
    return frames


def read_margins(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            vals = [float(r[k]) if r[k] not in ("", None) else np.nan for k in ("m_swap", "m_col", "m_row")]
            m = np.nanmin(vals) if not np.all(np.isnan(vals)) else np.nan
            out[(int(r["id"]), int(r["frame"]))] = (int(r["stage"]), 1e3 if np.isposinf(m) else m)
    return out


def seqs_from(seqmap):
    return [s.strip() for s in open(seqmap, encoding="utf-8").read().split()[1:] if s.strip()]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def cv_box(hist, f, vel_len=5):
    fs = sorted(x for x in hist if x < f)[-vel_len:]
    B = np.stack([hist[x] for x in fs])
    v = (B[-1] - B[0]) / max(fs[-1] - fs[0], 1) if len(fs) >= 2 else np.zeros(4)
    return B[-1] + v * (f - fs[-1])


# ------------------------------------------------------------- signals


def frame_signals(frames, margins):
    """Yields (f, {raw_id: (out_margin, int_margin, partner)}) causally."""
    hist = defaultdict(dict)
    for f in sorted(frames):
        cur = frames[f]
        sig = {}
        for t, (box, _) in cur.items():
            if f - 1 in hist[t]:
                p = cv_box(hist[t], f)
                own = iou(p, box)
                best, partner = 0.0, None
                for o, (ob, _) in cur.items():
                    if o != t:
                        v = iou(p, ob)
                        if v > best:
                            best, partner = v, o
                stage, im = margins.get((t, f), (0, np.nan))
                sig[t] = (own - best, im, partner)
        yield f, sig, hist
        for t, (box, _) in cur.items():
            hist[t][f] = box


def calibrate(a):
    om, im = [], []
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        margins = read_margins(os.path.join(a.margins, s + ".csv"))
        for _, sig, _ in frame_signals(frames, margins):
            for o, i, _ in sig.values():
                om.append(o)
                im.append(i)
    om, im = np.array(om), np.array(im)
    thr = {"rate": a.rate, "out_margin": float(np.quantile(om, a.rate)),
           "int_margin": float(np.nanquantile(im, a.rate)), "n": len(om)}
    union = (om <= thr["out_margin"]) | (np.nan_to_num(im, nan=np.inf) <= thr["int_margin"])
    thr["union_flag_rate"] = float(union.mean())
    json.dump(thr, open(a.out, "w"), indent=2)
    print(thr)


# ---------------------------------------------------------------- AGDC


@dataclass
class Params:
    use_out: bool = True        # 출력 margin 게이트
    use_int: bool = True        # 내부 마진 게이트
    resolve_frames: int = 3     # 두 트랙이 떨어진 상태가 이만큼 이어지면 판단
    close_iou: float = 0.05     # 이보다 많이 겹치면 아직 뭉친 상태
    max_open: int = 90          # 이벤트 최대 길이(프레임). 넘으면 유지로 닫음
    max_missing: int = 10       # 한쪽이 이만큼 안 보이면 유지로 닫음
    hist_len: int = 10          # 스냅샷에 쓰는 직전 프레임 수
    vel_len: int = 5
    vel_cap: int = 15           # 등속 외삽 최대 지평(프레임)
    lam_h: float = 1.0          # 높이 항 가중치
    delta_rel: float = 0.3      # swap < (1-δ)·keep 일 때만 교환 (현 상태 우대)
    delta_abs: float = 0.2      # keep − swap > δ_abs (높이 정규화 거리 단위)
    retro: bool = False         # True: 이벤트 시작부터 소급 교환 (near-online), False: 판단 시점부터


def snapshot(hist, f0, n):
    fs = sorted(x for x in hist if x < f0)[-n:]
    return {x: hist[x] for x in fs}


def extrap(snap, g, p: Params):
    fs = sorted(snap)
    use = fs[-p.vel_len:]
    c = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])  # noqa: E731
    last = snap[use[-1]]
    v = (c(last) - c(snap[use[0]])) / max(use[-1] - use[0], 1) if len(use) >= 2 else np.zeros(2)
    dt = min(g - use[-1], p.vel_cap)
    return c(last) + v * dt, last[3] - last[1]


def link_cost(snap, obs, p: Params):
    errs = []
    for g, b in obs.items():
        cp, h = extrap(snap, g, p)
        co = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        ho = b[3] - b[1]
        errs.append(np.linalg.norm(cp - co) / max(h, 1.0) + p.lam_h * abs(np.log(max(ho, 1.0) / max(h, 1.0))))
    return float(np.mean(errs))


def run_seq(frames, margins, thr, p: Params, seq, events_out):
    label = {}                       # raw id -> output label (현재)
    rows_out = {}                    # f -> {raw_id: label}  (소급 교환을 위해 프레임별로 보관)
    open_ev = {}                     # frozenset(t, q) -> dict
    busy = {}                        # raw id -> event key
    for f, sig, hist in frame_signals(frames, margins):
        cur = frames[f]
        for t in cur:
            label.setdefault(t, t)
        # 1) 새 이벤트 열기
        for t, (om, im, partner) in sig.items():
            flagged = (p.use_out and om <= thr["out_margin"]) or \
                      (p.use_int and np.isfinite(im) and im <= thr["int_margin"])
            if not flagged or partner is None or t in busy or partner in busy:
                continue
            s_t, s_q = snapshot(hist[t], f, p.hist_len), snapshot(hist[partner], f, p.hist_len)
            if len(s_t) < 3 or len(s_q) < 3:
                continue
            key = frozenset((t, partner))
            open_ev[key] = dict(a=t, b=partner, f0=f, snap={t: s_t, partner: s_q}, last_close=f,
                                last_seen={t: f, partner: f})
            busy[t] = busy[partner] = key
        # 2) 열린 이벤트 갱신·판단
        for key in list(open_ev):
            ev = open_ev[key]
            a_, b_ = ev["a"], ev["b"]
            for x in (a_, b_):
                if x in cur:
                    ev["last_seen"][x] = f
            both = a_ in cur and b_ in cur
            if both and iou(cur[a_][0], cur[b_][0]) > p.close_iou:
                ev["last_close"] = f
            for x in (a_, b_):
                if x in sig and sig[x][2] in (a_, b_) and (
                        (p.use_out and sig[x][0] <= thr["out_margin"]) or
                        (p.use_int and np.isfinite(sig[x][1]) and sig[x][1] <= thr["int_margin"])):
                    ev["last_close"] = f
            decision = None
            if f - ev["f0"] > p.max_open or any(f - ev["last_seen"][x] > p.max_missing for x in (a_, b_)):
                decision = ("timeout", None, None)
            elif both and f - ev["last_close"] >= p.resolve_frames:
                obs_f = [g for g in range(f - p.resolve_frames + 1, f + 1)
                         if g in frames and a_ in frames[g] and b_ in frames[g]]
                oa = {g: frames[g][a_][0] for g in obs_f}
                ob = {g: frames[g][b_][0] for g in obs_f}
                keep = link_cost(ev["snap"][a_], oa, p) + link_cost(ev["snap"][b_], ob, p)
                swap = link_cost(ev["snap"][a_], ob, p) + link_cost(ev["snap"][b_], oa, p)
                do = keep - swap > p.delta_abs and swap < (1 - p.delta_rel) * keep
                decision = ("swap" if do else "keep", keep, swap)
            if decision is None:
                continue
            kind, keep, swap = decision
            if kind == "swap":
                label[a_], label[b_] = label[b_], label[a_]
                if p.retro:
                    for g in range(ev["f0"], f):
                        r = rows_out.get(g)
                        if r is not None and a_ in r and b_ in r:
                            r[a_], r[b_] = r[b_], r[a_]
                        elif r is not None and (a_ in r or b_ in r):
                            # 한쪽만 보인 프레임: 상대 라벨로 바꿔 일관성 유지
                            if a_ in r:
                                r[a_] = label[a_]
                            if b_ in r:
                                r[b_] = label[b_]
            events_out.append(dict(seq=seq, a=a_, b=b_, f0=ev["f0"], f=f, decision=kind,
                                   keep=keep, swap=swap))
            del open_ev[key]
            busy.pop(a_, None)
            busy.pop(b_, None)
        rows_out[f] = {t: label[t] for t in cur}
    # 출력 라벨 충돌 방지: 같은 프레임에 같은 라벨이 둘이면 안 됨
    for f, r in rows_out.items():
        if len(set(r.values())) != len(r):
            raise RuntimeError(f"{seq} frame {f}: duplicate labels after relabel")
    return rows_out


def write_mot(path, frames, rows_out):
    with open(path, "w", encoding="utf-8") as fh:
        for f in sorted(frames):
            for t, (_, r) in frames[f].items():
                fh.write("%d,%d,%.4f,%.4f,%.4f,%.4f,1,-1,-1,-1\n" % (f, rows_out[f][t], r[2], r[3], r[4], r[5]))


# --------------------------------------------------- decision accuracy (GT)


def gt_match(frames, gt_path):
    gt = defaultdict(list)
    for r in np.loadtxt(gt_path, delimiter=",", ndmin=2):
        if r[6] > 0:
            gt[int(r[0])].append((int(r[1]), np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]])))
    from scipy.optimize import linear_sum_assignment
    m = {}
    for f, cur in frames.items():
        if f not in gt:
            continue
        ids = list(cur)
        M = np.array([[iou(cur[i][0], gb) for _, gb in gt[f]] for i in ids]) if ids and gt[f] else np.zeros((0, 0))
        if M.size == 0:
            continue
        r, c = linear_sum_assignment(-M)
        for i, j in zip(r, c):
            if M[i, j] >= 0.5:
                m[(ids[i], f)] = gt[f][j][0]
    return m


def judge(ev, m):
    """사건 전·후 GT로 실제로 바뀌었는지 판정: kept / swapped / other / unknown."""
    a, b, f0, f = ev["a"], ev["b"], ev["f0"], ev["f"]
    def before(x):
        for g in range(f0 - 1, f0 - 30, -1):
            if (x, g) in m:
                return m[(x, g)]
    def after(x):
        for g in range(f, f + 10):
            if (x, g) in m:
                return m[(x, g)]
    ga, gb, ha, hb = before(a), before(b), after(a), after(b)
    def role(h, own, other):
        if h is None:
            return "gone"
        return "own" if h == own else ("partner" if h == other else "third")
    ev["role_a"], ev["role_b"] = role(ha, ga, gb), role(hb, gb, ga)
    if None in (ga, gb, ha, hb):
        return "unknown"
    if ha == ga and hb == gb:
        return "kept"
    if ha == gb and hb == ga:
        return "swapped"
    return "other"


def run(a):
    p = Params()
    for kv in a.set:
        k, v = kv.split("=")
        typ = {fl.name: fl.type for fl in fields(Params)}[k]
        setattr(p, k, (v.lower() in ("1", "true", "yes")) if typ in ("bool", bool) else type(getattr(p, k))(v))
    thr = json.load(open(a.thr))
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    events = []
    judged = defaultdict(lambda: defaultdict(int))
    for s in seqs_from(a.seqmap):
        frames = read_mot(os.path.join(a.res, s + ".txt"))
        margins = read_margins(os.path.join(a.margins, s + ".csv"))
        n0 = len(events)
        rows_out = run_seq(frames, margins, thr, p, s, events)
        write_mot(os.path.join(out_dir, s + ".txt"), frames, rows_out)
        if a.gt_root:
            m = gt_match(frames, os.path.join(a.gt_root, s, "gt", "gt.txt"))
            for ev in events[n0:]:
                ev["truth"] = judge(ev, m)
                judged[ev["decision"]][ev["truth"]] += 1
    with open(os.path.join(a.out, a.name + "_events.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["seq", "a", "b", "f0", "f", "decision", "keep", "swap", "truth",
                                       "role_a", "role_b"],
                           restval="")
        w.writeheader()
        w.writerows(events)
    summ = {"params": asdict(p), "thr": thr, "n_events": len(events),
            "decisions": {k: sum(1 for e in events if e["decision"] == k) for k in ("swap", "keep", "timeout")},
            "decision_vs_truth": {k: dict(v) for k, v in judged.items()}}
    json.dump(summ, open(os.path.join(a.out, a.name + "_summary.json"), "w"), indent=2)
    print(json.dumps({k: summ[k] for k in ("n_events", "decisions", "decision_vs_truth")}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--res", required=True)
        sp.add_argument("--margins", required=True)
        sp.add_argument("--seqmap", required=True)
        sp.add_argument("--out", required=True)
        if name == "calibrate":
            sp.add_argument("--rate", type=float, default=0.025)
        else:
            sp.add_argument("--thr", required=True)
            sp.add_argument("--name", default="agdc")
            sp.add_argument("--gt_root")
            sp.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    calibrate(a) if a.cmd == "calibrate" else run(a)


if __name__ == "__main__":
    main()
