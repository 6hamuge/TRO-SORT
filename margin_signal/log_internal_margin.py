"""0단계: OA-SORT 1단계 할당의 내부 비용 마진 기록 (추적 결과는 바꾸지 않음).

검출 캐시(det_cache)로 OA-SORT를 재생하며 프레임마다 다음을 남긴다.
- 1단계에서 매칭된 트랙: 비용 행렬 C(검출 x 트랙, linear_assignment에 들어간 최종값)로 계산한 마진
    m_swap : 다른 1단계 매칭 쌍과 맞바꿀 때 늘어나는 총비용의 최솟값
    m_col  : 이 트랙에 다른 검출을 붙일 때 늘어나는 비용의 최솟값
    m_row  : 이 검출을 다른 트랙이 가져갈 때 늘어나는 비용의 최솟값
    s_*    : 같은 정의를 OAO 보정 HMIoU 유사도만으로 계산한 값 (방향·TCM 항 제외)
- 모든 출력 트랙: 그 프레임에서 어느 단계로 연결됐는지 (1, 2=BYTE, 3=OCR 재매칭, 4=신규, 0=미매칭)

  cd $REPO && PYTHONPATH=$REPO python log_internal_margin.py --repo $REPO --code_dir CODE_DIR \
      --det_cache DET_CACHE --sequence dancetrack0004 --output OUT
결과: OUT/oa_sort/<seq>.txt (MOT, A와 바이트 단위로 같아야 함), OUT/margins/<seq>.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def load_cache(folder: Path):
    data = np.load(folder / "detections.npz")
    splits = np.cumsum(data["counts"])[:-1]
    detections = [d.astype(np.float32) for d in np.split(data["boxes"], splits)]
    sizes = [tuple(int(v) for v in s) for s in data["sizes"]]
    with (folder / "tracker_spec.pkl").open("rb") as f:   # 팀이 직접 만든 캐시
        tracker_spec = pickle.load(f)
    return detections, sizes, tracker_spec


def pair_margins(C, matches):
    """C: dets x trks (minimize). matches: accepted (d, t). Returns {t: (m_swap, m_col, m_row)}."""
    out = {}
    n_d, n_t = C.shape
    for d, t in matches:
        base = C[d, t]
        col = np.delete(C[:, t], d)
        row = np.delete(C[d, :], t)
        m_col = float(col.min() - base) if len(col) else np.inf
        m_row = float(row.min() - base) if len(row) else np.inf
        m_swap = np.inf
        for d2, t2 in matches:
            if t2 == t:
                continue
            m_swap = min(m_swap, float(C[d2, t] + C[d, t2] - base - C[d2, t2]))
        out[int(t)] = (m_swap, m_col, m_row)
    return out


def make_logging_tracker(OASort, oa_sort_impl):
    highs = inspect.getclosurevars(OASort._associate_high).nonlocals["high_associations"]
    holder = {}

    for fn in highs.values():
        g = fn.__globals__
        if g.get("_margin_wrapped"):
            continue
        original_la = g["linear_assignment"]

        def recording_la(cost, _orig=original_la):
            holder["cost"] = np.array(cost, dtype=np.float64, copy=True)
            return _orig(cost)
        g["linear_assignment"] = recording_la
        g["_margin_wrapped"] = True

    class MarginLogging(OASort):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.margin_rows = []
            self._frame = 0

        def update(self, detections, img_info, img_size):
            self._frame += 1
            self._stage1 = {}
            self._stage2 = set()
            ret = super().update(detections, img_info, img_size)
            ids_out = set(int(r[4]) for r in np.asarray(ret).reshape(-1, 5))
            for trk in self.trackers:
                out_id = trk.id + 1
                if out_id not in ids_out:
                    continue
                if out_id in self._stage1:
                    stage, m = 1, self._stage1[out_id]
                elif out_id in self._stage2:
                    stage, m = 2, None
                elif trk.time_since_update == 0 and trk.age > 0:
                    stage, m = 3, None          # OCR 재매칭 (1·2단계가 아닌 갱신)
                elif trk.time_since_update == 0:
                    stage, m = 4, None          # 이번 프레임에 새로 생긴 트랙
                else:
                    stage, m = 0, None
                row = {"frame": self._frame, "id": out_id, "stage": stage}
                if m is not None:
                    row.update(m)
                self.margin_rows.append(row)
            return ret

        def _associate_high(self, original, detections, predictions, *args, **kwargs):
            holder.pop("cost", None)
            ids = [trk.id + 1 for trk in self.trackers]
            if len(ids) != len(predictions):
                raise RuntimeError("tracker list and predictions are out of sync")
            result = super()._associate_high(original, detections, predictions, *args, **kwargs)
            matches = np.asarray(result[0], dtype=int).reshape(-1, 2)
            if "cost" in holder and len(matches):
                C = holder["cost"]
                cfg = self.oa_config
                raw = self.asso_func(detections, predictions)
                coef = oa_sort_impl.occlusion_coefficients(predictions[:, :4], self.image_hw, cfg)
                S = -oa_sort_impl.occlusion_aware_similarity(raw, coef, cfg.tau)
                full = pair_margins(C, matches)
                sim = pair_margins(S, matches)
                for d, t in matches:
                    a, b = full[int(t)], sim[int(t)]
                    self._stage1[ids[t]] = {
                        "m_swap": a[0], "m_col": a[1], "m_row": a[2],
                        "s_swap": b[0], "s_col": b[1], "s_row": b[2],
                        "oc_pred": float(coef[t]), "cost": float(C[d, t]),
                    }
            return result

        def _update_low(self, track_index, detection, prediction):
            self._stage2.add(self.trackers[track_index].id + 1)
            return super()._update_low(track_index, detection, prediction)

    return MarginLogging


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--code_dir", required=True, type=Path)
    p.add_argument("--det_cache", required=True, type=Path)
    p.add_argument("--sequence", required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()

    sys.path.insert(0, str(a.code_dir.resolve()))
    import oa_sort_impl  # noqa: E402
    import oa_sort_val_runner as runner  # noqa: E402

    detections, sizes, tracker_spec = load_cache(a.det_cache / a.sequence)
    base = importlib.import_module("trackers.hybrid_sort_tracker.hybrid_sort")
    kf = importlib.import_module("trackers.hybrid_sort_tracker.kalmanfilter_score_new")
    targs, tkwargs = tracker_spec
    bound = inspect.signature(base.Hybrid_Sort).bind(*targs, **tkwargs)
    bound.apply_defaults()
    bound.arguments["asso_func"] = "Height_Modulated_IoU"   # run_oa_flow.py 와 동일
    bound.arguments["use_byte"] = True

    OASort = oa_sort_impl.make_oa_tracker(base, kf.KalmanFilterNew_score_new)
    Tracker = make_logging_tracker(OASort, oa_sort_impl)
    cfg = oa_sort_impl.OAConfig(tau=0.15, depth_pixels=5, gaussian=True)
    tracker = Tracker(*bound.args, **bound.kwargs, oa_config=replace(cfg, use_oao=True, use_bam=True))

    rows = []
    for f, (hw, boxes) in enumerate(zip(sizes, detections), 1):
        rows.append((f, np.array(tracker.update(boxes.copy(), hw, hw), dtype=float).reshape(-1, 5)))

    out_dir = a.output / "oa_sort"
    out_dir.mkdir(parents=True, exist_ok=True)
    min_box_area = float(getattr(tracker.args, "min_box_area", 0))
    with (out_dir / f"{a.sequence}.txt").open("w", encoding="utf-8") as fh:
        for f, tr in rows:
            runner.record_frame(tr, f, fh, min_box_area)

    keys = ["frame", "id", "stage", "m_swap", "m_col", "m_row", "s_swap", "s_col", "s_row", "oc_pred", "cost"]
    mdir = a.output / "margins"
    mdir.mkdir(parents=True, exist_ok=True)
    with (mdir / f"{a.sequence}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(tracker.margin_rows)
    print(a.sequence, "frames", len(rows), "margin rows", len(tracker.margin_rows), flush=True)


if __name__ == "__main__":
    main()
