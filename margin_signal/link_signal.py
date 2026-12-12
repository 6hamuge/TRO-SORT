"""실제 margin 신호를 노이즈 오라클과 같은 단위(연결)로 잰다.

연결 = 출력 트랙-프레임 하나. 틀린 연결 = 그 박스의 GT가 트랙의 직전 GT와 다름(compare_signals 의 sw=1,
cut_oracle 의 '틀린 연결'과 같은 정의). 표시 비율 q 마다
  r = 틀린 연결 중 표시된 비율,  f = 나머지 연결 중 표시된 비율.
  python link_signal.py --occflow SNAP --gt_root VAL --res RUN/oa_sort --margins RUN/margins --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace

import numpy as np
from scipy.stats import rankdata

import compare_signals as cs

RATES = (0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20)


def main():
    ap = argparse.ArgumentParser()
    for k in ("occflow", "gt_root", "res", "margins", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.occflow)
    from occflow import io_utils as io
    from occflow.exitpred import occ_coef
    from occflow.geometry import iou_matrix

    rows = cs.build_rows(Namespace(gt_root=a.gt_root, res=a.res, margins=a.margins), iou_matrix, occ_coef, io)
    n = len(rows)
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    wrong = col("sw").astype(bool)
    m_min = np.fmin(np.fmin(col("m_swap"), col("m_col")), col("m_row"))
    s_min = np.fmin(np.fmin(col("s_swap"), col("s_col")), col("s_row"))
    for arr in (m_min, s_min):
        arr[np.isposinf(arr)] = 1e3
    neg = lambda x: np.where(np.isfinite(x), -x, -1e9)  # noqa: E731  (1단계가 아닌 연결은 맨 뒤)
    out_m = -col("margin")
    signals = {
        "out_margin (H5)": out_m,
        "int_min": neg(m_min),
        "sim_min": neg(s_min),
        "fuse max(rank_out, rank_int)": np.maximum(rankdata(out_m) / n, rankdata(neg(m_min)) / n),
    }
    rep = {"n_links": n, "n_wrong": int(wrong.sum()), "signals": {}}
    for name, sc in signals.items():
        order = np.argsort(-sc, kind="stable")
        pts = {}
        for q in RATES:
            fl = np.zeros(n, dtype=bool)
            fl[order[:int(np.ceil(q * n))]] = True
            pts["flag%.1f%%" % (q * 100)] = {
                "r": float(fl[wrong].mean()), "f": float(fl[~wrong].mean()),
                "true_cuts": int((fl & wrong).sum()), "false_cuts": int((fl & ~wrong).sum()),
                "precision": float(wrong[fl].mean())}
        rep["signals"][name] = pts
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(f"links {n}, wrong {int(wrong.sum())} ({wrong.mean():.4f})")
    for name, pts in rep["signals"].items():
        print(name)
        for k, v in pts.items():
            print(f"  {k:>9}  r={v['r']:.3f}  f={v['f']:.4f}  prec={v['precision']:.3f}  "
                  f"true={v['true_cuts']}  false={v['false_cuts']}")


if __name__ == "__main__":
    main()
