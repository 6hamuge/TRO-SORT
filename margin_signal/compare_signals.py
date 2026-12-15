"""0단계 평가: 내부 비용 마진 vs 출력 박스 margin(H5-1) — 트랙 측 ID 교환을 얼마나 잡는가.

교환 정의·창·표시 비율별 재현율은 yeonwoo/occflow/tools/uncertainty_signal.py (H5-1)와 같다.
  python compare_signals.py --occflow OCCFLOW --gt_root VAL --res RUN/oa_sort --margins RUN/margins --out OUT.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

RATES = (0.01, 0.02, 0.05, 0.10, 0.20)


def cv_box(track, f, vel_len=5):
    fs = sorted(x for x in track if x < f)[-vel_len:]
    B = np.stack([track[x] for x in fs])
    v = (B[-1] - B[0]) / max(fs[-1] - fs[0], 1) if len(fs) >= 2 else np.zeros(4)
    return B[-1] + v * (f - fs[-1])


def load_margins(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(int(r["id"]), int(r["frame"]))] = {
                k: (float(v) if v not in ("", None) else np.nan) for k, v in r.items()
                if k not in ("id", "frame")}
    return out


def build_rows(a, iou_matrix, occ_coef, io):
    rows = []
    for s in io.list_sequences(a.gt_root):
        out = io.to_frame_dict(io.read_mot_txt(io.find_result_file(a.res, s)))
        gt = io.to_frame_dict(io.load_gt(os.path.join(a.gt_root, s, "gt", "gt.txt")))
        mg_int = load_margins(os.path.join(a.margins, s + ".csv"))
        tracks = defaultdict(dict)
        for f, (ids, B, _) in out.items():
            for i, b in zip(ids, B):
                tracks[int(i)][f] = b
        match = {}
        for f, (ids, B, _) in out.items():
            if f not in gt:
                continue
            gids, GB, _ = gt[f]
            M = iou_matrix(B, GB)
            r, c = linear_sum_assignment(-M)
            for i, j in zip(r, c):
                if M[i, j] >= 0.5:
                    match[(int(ids[i]), f)] = int(gids[j])
        for t, tr in tracks.items():
            last_g = None
            for f in sorted(tr):
                g = match.get((t, f))
                sw = int(g is not None and last_g is not None and g != last_g)
                if g is not None:
                    last_g = g
                if f - 1 not in tr:
                    continue
                ids, B, _ = out[f - 1]
                oc = occ_coef(tr[f - 1], B[ids != t])
                p = cv_box(tr, f)
                ids_f, B_f, _ = out[f]
                own = iou_matrix(p[None], tr[f][None])[0, 0]
                oth = B_f[ids_f != t]
                alt = iou_matrix(p[None], oth)[0].max() if len(oth) else 0.0
                m = mg_int.get((t, f))
                if m is None:
                    raise RuntimeError(f"no internal record for {s} id {t} frame {f}")
                rows.append(dict(seq=s, tid=t, f=f, oc=oc, margin=own - alt, sw=sw, **m))
    return rows


def recall_curve(score, sw_idx):
    order = np.argsort(-score, kind="stable")
    curve = {}
    for q in RATES:
        k = int(np.ceil(q * len(score)))
        fl = np.zeros(len(score), dtype=bool)
        fl[order[:k]] = True
        curve["top%d%%" % round(q * 100)] = float(np.mean([fl[i].any() for i in sw_idx]))
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--occflow", required=True, help="yeonwoo/occflow (읽기 전용으로 io·geometry 함수만 사용)")
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--margins", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=int, default=5)
    a = ap.parse_args()
    sys.path.insert(0, a.occflow)
    from occflow import io_utils as io
    from occflow.exitpred import occ_coef
    from occflow.geometry import iou_matrix

    rows = build_rows(a, iou_matrix, occ_coef, io)
    n = len(rows)
    key = {(r["seq"], r["tid"], r["f"]): i for i, r in enumerate(rows)}
    pos = np.zeros(n, dtype=bool)
    sw_idx, sw_rows = [], []
    for i, r in enumerate(rows):
        if r["sw"]:
            idx = [key[(r["seq"], r["tid"], f)] for f in range(r["f"] - a.win, r["f"] + 1)
                   if (r["seq"], r["tid"], f) in key]
            pos[idx] = True
            sw_idx.append(idx)
            sw_rows.append(i)

    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    stage = col("stage").astype(int)
    s1 = stage == 1
    LOW = -1e9   # 1단계가 아닌 프레임: 표시 순위 맨 뒤

    def neg(x, fill=LOW):
        v = -x
        v[~np.isfinite(v)] = fill if fill is not None else np.nan
        return v

    out_m = -col("margin")
    m_swap, m_col, m_row = col("m_swap"), col("m_col"), col("m_row")
    s_swap, s_col, s_row = col("s_swap"), col("s_col"), col("s_row")
    m_min = np.fmin(np.fmin(m_swap, m_col), m_row)
    s_min = np.fmin(np.fmin(s_swap, s_col), s_row)
    # inf(경쟁자 없음) 는 아주 확실한 연결 -> 큰 마진으로 취급
    for arr in (m_swap, m_col, m_row, m_min, s_swap, s_col, s_row, s_min):
        arr[np.isposinf(arr)] = 1e3

    signals = {
        "out_margin (H5)": out_m,
        "int_swap": neg(m_swap), "int_col": neg(m_col), "int_row": neg(m_row), "int_min": neg(m_min),
        "sim_swap": neg(s_swap), "sim_min": neg(s_min),
    }
    # 단계 정보: 1단계가 아닌 연결(BYTE·OCR·신규)을 맨 앞에 두는 변형
    stage_first = neg(m_min, fill=1e9)
    signals["int_min + non-stage1 first"] = stage_first
    # 출력 margin과 결합 (순위 기준)
    r_out = rankdata(out_m) / n
    r_int = rankdata(neg(m_min)) / n
    signals["fuse max(rank_out, rank_int)"] = np.maximum(r_out, r_int)
    signals["fuse mean(rank_out, rank_int)"] = (r_out + r_int) / 2

    rep = {"n_track_frames": n, "n_switches": len(sw_idx), "base_rate": float(pos.mean()),
           "signals": {}}
    for name, sc in signals.items():
        rep["signals"][name] = {
            "auroc_all": float(roc_auc_score(pos, sc)),
            "auroc_stage1_only": float(roc_auc_score(pos[s1], sc[s1])),
            "recall_at_flag_rate": recall_curve(sc, sw_idx),
        }

    # 교환 프레임이 어느 단계 연결에서 났는가 (내부 마진의 적용 범위)
    sw_stage = Counter(int(stage[i]) for i in sw_rows)
    all_stage = Counter(int(x) for x in stage)
    rep["switch_stage"] = {str(k): {"switches": sw_stage.get(k, 0), "track_frames": all_stage[k],
                                    "switch_per_1k": 1000 * sw_stage.get(k, 0) / all_stage[k]}
                           for k in sorted(all_stage)}
    rep["stage1_share_of_track_frames"] = float(s1.mean())
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)

    print(f"track-frames {n}, switches {len(sw_idx)}, base rate {pos.mean():.4f}, stage1 share {s1.mean():.3f}")
    print("switch stage:", rep["switch_stage"])
    hdr = "%-32s %7s %7s " % ("signal", "AUC", "AUC_s1") + " ".join("%6s" % k for k in
                                                                    rep["signals"]["int_swap"]["recall_at_flag_rate"])
    print(hdr)
    for name, v in rep["signals"].items():
        print("%-32s %7.4f %7.4f " % (name, v["auroc_all"], v["auroc_stage1_only"])
              + " ".join("%6.3f" % x for x in v["recall_at_flag_rate"].values()))


if __name__ == "__main__":
    main()
