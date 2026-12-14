"""0단계: 겹침·비선형 상황에서의 실패 원인 분석 (인물 단위 겹침 이벤트 참여).

겹침 이벤트(H2와 공유): GT 인물 p 가 다른 사람과 IoU >= --iou 인 프레임이 --min_len 프레임 이상 연속된 구간.
  하나의 (p, 구간)이 '참여' 1개. 오류 없이 지나간 참여도 모두 센다.
축:
  n_people : 구간 동안 p 와 접촉 그래프로 이어진 사람 수 (p 포함) -> 2 / 3+
  duration : 구간 길이(프레임) -> val GT 중앙값으로 short / long
  nl_center: [s-W, s+W] 창에서 GT 중심 궤적에 등속(직선) 맞춘 잔차 RMS / 평균 박스 높이
  nl_prepost: [s-W, s-1] 와 [e+1, e+W] 각각의 같은 잔차의 평균 (둘 다 있어야 함)
오류 귀속: analyze_failures 의 *_events.csv 중 category 1(즉시 교환), 2(끊긴 뒤 다른 ID).
  R(이전 ID 복귀)은 회복이라 제외. 오류 프레임이 [s, e+k] 안이면 그 참여의 오류(여럿이면 가장 늦게 시작한 구간).
  어디에도 안 속하면 '겹침 무관'.
판정: 시퀀스 단위 부트스트랩(참여를 합쳐 오류율 계산), 두 구간 오류율 차이의 95% CI 가 0 포함 -> 축 제외.

  python tools/stage0_overlap.py --gt_root VAL --events oa_sort=A/oa_sort_events.csv hybrid=A/hybrid_events.csv --out OUT
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from occflow.geometry import iou_matrix  # noqa: E402
from occflow.io_utils import list_sequences, load_gt, to_frame_dict  # noqa: E402


# ------------------------------------------------------------------ GT 이벤트
def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def cv_residual(fr, traj):
    """등속(직선) 적합 잔차 RMS / 평균 높이. fr: 프레임 배열, traj: {f: (cx, cy, h)}"""
    pts = np.array([traj[f] for f in fr])
    t = np.asarray(fr, float)
    A = np.stack([t, np.ones_like(t)], 1)
    res = []
    for k in (0, 1):
        coef, *_ = np.linalg.lstsq(A, pts[:, k], rcond=None)
        res.append(pts[:, k] - A @ coef)
    rms = np.sqrt(np.mean(res[0] ** 2 + res[1] ** 2))
    return float(rms / max(pts[:, 2].mean(), 1e-6))


def gt_participations(seq, gt_arr, a):
    fd = to_frame_dict(gt_arr)
    traj = defaultdict(dict)
    over = defaultdict(list)          # p -> 겹침 프레임
    comp_at = defaultdict(dict)       # p -> {f: set(component)}
    for f in sorted(fd):
        ids, boxes, _ = fd[f]
        for i, b in zip(ids, boxes):
            traj[int(i)][f] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1])
        if len(ids) < 2:
            continue
        M = iou_matrix(boxes, boxes)
        np.fill_diagonal(M, 0)
        parent = list(range(len(ids)))
        for p, q in zip(*np.nonzero(np.triu(M >= a.iou, 1))):
            parent[find(parent, p)] = find(parent, q)
        groups = defaultdict(set)
        for k in range(len(ids)):
            groups[find(parent, k)].add(int(ids[k]))
        for k in range(len(ids)):
            g = groups[find(parent, k)]
            if len(g) > 1:
                pid = int(ids[k])
                over[pid].append(f)
                comp_at[pid][f] = g
    rows = []
    W = a.W
    for p, frs in over.items():
        runs, cur = [], [frs[0]]
        for f in frs[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        tp = traj[p]
        for r in runs:
            if len(r) < a.min_len:
                continue
            s, e = r[0], r[-1]
            people = set().union(*(comp_at[p][f] for f in r))
            c = [f for f in range(s - W, s + W + 1) if f in tp]
            pre = [f for f in range(s - W, s) if f in tp]
            post = [f for f in range(e + 1, e + W + 1) if f in tp]
            nl_c = cv_residual(c, tp) if len(c) >= W + 1 else np.nan
            nl_pp = (cv_residual(pre, tp) + cv_residual(post, tp)) / 2 if min(len(pre), len(post)) >= 5 else np.nan
            rows.append(dict(seq=seq, gt_id=p, start=s, end=e, duration=e - s + 1, n_people=len(people),
                             nl_center=nl_c, nl_prepost=nl_pp))
    return rows


# ------------------------------------------------------------------ 오류 귀속
def load_errors(path):
    errs = defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["category"] in ("1", "2"):
                errs[(r["seq"], int(r["gt_id"]))].append((int(r["frame"]), r["category"], r["kind"]))
    return errs


def attribute(parts, errs, k):
    by_person = defaultdict(list)
    for i, p in enumerate(parts):
        by_person[(p["seq"], p["gt_id"])].append(i)
    flags = [dict(error=0, err_type="") for _ in parts]
    unrelated = defaultdict(int)
    total = defaultdict(int)
    for key, lst in errs.items():
        for f, cat, kind in sorted(lst):
            total[cat] += 1
            cand = [i for i in by_person.get(key, []) if parts[i]["start"] <= f <= parts[i]["end"] + k]
            if not cand:
                unrelated[cat] += 1
                continue
            i = max(cand, key=lambda j: parts[j]["start"])
            if not flags[i]["error"]:
                flags[i] = dict(error=1, err_type="immediate" if cat == "1" else "break")
    return flags, dict(total), dict(unrelated)


# ------------------------------------------------------------------ 통계
def boot_diff(seq_of, err, hi, lo, seqs, B, rng):
    """hi/lo: bool 마스크. 반환: (rate_lo, rate_hi, diff, ci_lo, ci_hi, n_lo, n_hi)"""
    idx = defaultdict(list)
    for i, s in enumerate(seq_of):
        idx[s].append(i)
    idx = {s: np.array(v) for s, v in idx.items()}

    def rates(sample):
        ii = np.concatenate([idx[s] for s in sample if s in idx])
        h, l = hi[ii], lo[ii]
        rh = err[ii][h].mean() if h.any() else np.nan
        rl = err[ii][l].mean() if l.any() else np.nan
        return rl, rh

    rl, rh = rates(seqs)
    diffs = []
    for _ in range(B):
        a, b = rates(rng.choice(seqs, len(seqs), replace=True))
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(b - a)
    lo_ci, hi_ci = np.percentile(diffs, [2.5, 97.5])
    return dict(rate_low=rl, rate_high=rh, diff=rh - rl, ci=[float(lo_ci), float(hi_ci)],
                n_low=int(lo.sum()), n_high=int(hi.sum()), keep=bool(lo_ci > 0 or hi_ci < 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--events", nargs="+", required=True, help="name=path/to/<name>_events.csv")
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.1)
    ap.add_argument("--min_len", type=int, default=3)
    ap.add_argument("--W", type=int, default=10)
    ap.add_argument("--attr_k", type=int, default=30)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    seqs = a.seqs or list_sequences(a.gt_root)
    parts = []
    for s in seqs:
        parts += gt_participations(s, load_gt(os.path.join(a.gt_root, s, "gt", "gt.txt")), a)
    # 구간 경계: val GT 중앙값 (추적 결과와 무관)
    dur = np.array([p["duration"] for p in parts], float)
    nlc = np.array([p["nl_center"] for p in parts], float)
    nlp = np.array([p["nl_prepost"] for p in parts], float)
    med = dict(duration=float(np.median(dur)), nl_center=float(np.nanmedian(nlc)),
               nl_prepost=float(np.nanmedian(nlp)))
    ok_c, ok_p = np.isfinite(nlc), np.isfinite(nlp)
    rho_c = spearmanr(dur[ok_c], nlc[ok_c]).correlation
    rho_p = spearmanr(dur[ok_p], nlp[ok_p]).correlation
    npl = np.array([p["n_people"] for p in parts])
    axes = {
        "n_people (3+ vs 2)": (npl >= 3, npl == 2),
        "duration (long vs short)": (dur > med["duration"], dur <= med["duration"]),
        "nl_center (high vs low)": (ok_c & (nlc > med["nl_center"]), ok_c & (nlc <= med["nl_center"])),
        "nl_prepost (high vs low)": (ok_p & (nlp > med["nl_prepost"]), ok_p & (nlp <= med["nl_prepost"])),
    }
    explore = {
        "3+ & long": (npl >= 3) & (dur > med["duration"]),
        "3+ & nl_center high": (npl >= 3) & ok_c & (nlc > med["nl_center"]),
        "long & nl_center high": (dur > med["duration"]) & ok_c & (nlc > med["nl_center"]),
    }
    seq_of = np.array([p["seq"] for p in parts])
    report = dict(params=vars(a), n_participations=len(parts), medians=med,
                  spearman_duration_vs_nl=dict(center=float(rho_c), prepost=float(rho_p)), trackers={})
    print("participations=%d  medians=%s" % (len(parts), {k: round(v, 4) for k, v in med.items()}))
    print("spearman(duration, nl): center=%.3f prepost=%.3f" % (rho_c, rho_p))

    for spec in a.events:
        name, path = spec.split("=", 1)
        flags, total, unrelated = attribute(parts, load_errors(path), a.attr_k)
        err = np.array([f["error"] for f in flags], float)
        rng = np.random.default_rng(a.seed)
        res = dict(errors_total=total, errors_unrelated=unrelated, overall_rate=float(err.mean()),
                   err_types={t: int(sum(f["err_type"] == t for f in flags)) for t in ("immediate", "break")},
                   axes={}, explore={})
        print("\n== %s  overall error rate %.4f  errors(cat1/cat2)=%s  unrelated=%s  types=%s" % (
            name, err.mean(), total, unrelated, res["err_types"]))
        print("%-26s %8s %8s %8s %8s %9s %20s %6s" % ("axis", "n_low", "n_high", "r_low", "r_high", "diff", "95% CI", "keep"))
        for ax, (hi, lo) in axes.items():
            r = boot_diff(seq_of, err, hi, lo, seqs, a.boot, rng)
            res["axes"][ax] = r
            print("%-26s %8d %8d %8.4f %8.4f %+9.4f [%+.4f, %+.4f] %6s" % (
                ax, r["n_low"], r["n_high"], r["rate_low"], r["rate_high"], r["diff"], r["ci"][0], r["ci"][1],
                "keep" if r["keep"] else "drop"))
        for ex, m in explore.items():
            res["explore"][ex] = dict(n=int(m.sum()), rate=float(err[m].mean()) if m.any() else None)
            print("  [탐색] %-24s n=%-6d rate=%.4f" % (ex, m.sum(), err[m].mean() if m.any() else float("nan")))
        report["trackers"][name] = res
        with open(os.path.join(a.out, "%s_participations.csv" % name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(parts[0]) + ["error", "err_type"])
            w.writeheader()
            for p, fl in zip(parts, flags):
                w.writerow({**p, **fl})
    with open(os.path.join(a.out, "stage0_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
