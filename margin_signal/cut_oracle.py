"""'잘못 잇느니 끊기' 오라클: 트랙이 직전에 따라가던 사람(GT)과 다른 사람의 검출에 붙는 연결을 막는다.

추적기의 세 연결 단계(1단계·BYTE·OCR)가 모두 self.asso_func 를 부르므로, 이 함수를 감싸
금지 쌍의 유사도를 -1 로 만든다. 막힌 검출은 다른 트랙·재연결·새 트랙으로 가고, 막힌 트랙은 놓친 상태가 된다.
재연결(occflow relink) 단계에는 적용하지 않는다.

  cd $REPO && PYTHONPATH=$REPO python cut_oracle.py --repo $REPO --code_dir CODE_DIR --occflow SNAP \
      --det_cache DET_CACHE --gt_root VAL --sequence dancetrack0004 --output OUT \
      --modes cut_null,cut,cut_grave,cut_relink
결과: OUT/<mode>/<seq>.txt, OUT/<seq>_cut_summary.json
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

MODES = {  # mode -> (relink preset, oracle)
    "cut_null": ("relink_null", None),
    # redirect: 금지 쌍만 -1 -> 트랙이 남은 후보 중 정답을 고르게 됨 (GT 할당 상한, 끊기 오라클 아님)
    "redir": ("relink_null", "redirect"),
    "redir_grave": ("relink_grave", "redirect"),
    # choice: 추적기가 실제로 다른 사람을 고른 경우에만 그 트랙을 이번 프레임에서 빼고 다시 푼다 (끊기 상한)
    "cutc": ("relink_null", "choice"),
    "cutc_grave": ("relink_grave", "choice"),
    "cutc_relink": ("relink", "choice"),
    # ambig: 다른 사람 검출이 후보(유사도 > 문턱)로 들어오면 추적기 선택과 관계없이 그 트랙을 뺀다
    "cuta": ("relink_null", "ambig"),
    "cuta_grave": ("relink_grave", "ambig"),
    "cuta_relink": ("relink", "ambig"),
}
# 노이즈 오라클: cutn_r{재현율}_f{오경보율}[_b{지속}]  (choice + R-grave)
#   틀린 연결을 확률 r 로 끊고, 맞는 연결을 확률 f 로 잘못 끊는다. _bL: 오경보가 L 프레임 연속(시작 확률 f/L).
NOISE_RE = re.compile(r"^cutn_r([0-9.]+)_f([0-9.]+)(?:_b(\d+))?$")


def parse_mode(mode):
    if mode in MODES:
        return MODES[mode] + (None,)
    m = NOISE_RE.match(mode)
    if not m:
        raise KeyError(mode)
    return "relink_grave", "choice", (float(m.group(1)), float(m.group(2)), int(m.group(3) or 0))


def load_cache(folder: Path):
    data = np.load(folder / "detections.npz")
    splits = np.cumsum(data["counts"])[:-1]
    detections = [d.astype(np.float32) for d in np.split(data["boxes"], splits)]
    sizes = [tuple(int(v) for v in s) for s in data["sizes"]]
    with (folder / "tracker_spec.pkl").open("rb") as f:   # 팀이 직접 만든 캐시
        tracker_spec = pickle.load(f)
    return detections, sizes, tracker_spec


def load_gt(path):
    gt = defaultdict(list)
    for r in np.loadtxt(path, delimiter=",", ndmin=2):
        if r[6] > 0:
            gt[int(r[0])].append((int(r[1]), np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]])))
    return gt


def iou_mat(A, B):
    A = np.asarray(A, float)[:, None, :4]
    B = np.asarray(B, float)[None, :, :4]
    ix = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    iy = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    inter = ix * iy
    ua = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1]) + (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1]) - inter
    return np.where(ua > 0, inter / np.maximum(ua, 1e-9), 0.0)


def key(b):
    return tuple(np.round(np.asarray(b[:4], float), 2))


def make_cut_tracker(OAFlowSort):
    class CutOracle(OAFlowSort):
        def __init__(self, *args, gt=None, oracle=None, noise=None, seed="", **kwargs):
            super().__init__(*args, **kwargs)
            self._gt = gt
            self._oracle = oracle
            self._last_gt = {}            # track id -> 직전에 따라가던 GT
            self._det_gt = {}
            self._blocked = set()         # 이번 프레임에 연결이 막힌 트랙 id
            self._stage1 = False
            self.cut_stats = Counter()
            self._r, self._f, self._burst = noise or (1.0, 0.0, 0)
            self._seed = seed
            self._frame = 0
            self._decided = {}
            self._burst_until = {}
            base_func = self.asso_func

            def guarded(dets, trks, _f=base_func):
                S = np.array(_f(dets, trks), dtype=float)
                if self._oracle is None or S.size == 0:
                    return S
                stage3 = (not self._stage1) and np.asarray(trks).shape[1] == 5
                by_index = self._stage1 and S.shape[1] == len(self.trackers)
                for j in range(S.shape[1]):
                    # 1단계: 열 순서 = 추적기 순서 -> 인덱스로 찾는다 (박스가 같은 트랙이 둘이면 박스 비교는 엉뚱한 트랙을 막음)
                    tid = int(self.trackers[j].id) if by_index else self._track_of(trks[j], last=stage3)
                    if tid is None:
                        continue
                    if tid in self._blocked:
                        S[:, j] = -1.0
                        continue
                    g_t = self._last_gt.get(tid)
                    wrong = [] if g_t is None else [i for i in range(S.shape[0])
                                                    if self._det_gt.get(key(dets[i])) not in (None, g_t)]
                    if self._oracle == "choice" and stage3:
                        # OCR 단계: 다른 사람 검출이 후보면 확률 r 로, 아니고 후보가 있으면 확률 f 로 뺀다
                        if wrong and S[wrong, j].max() > self.iou_threshold:
                            cut = self._decide_wrong(tid, "s3")
                        elif S.shape[0] and S[:, j].max() > self.iou_threshold:
                            cut = self._decide_false(tid, "s3")
                        else:
                            cut = False
                        if cut:
                            self._blocked.add(tid)
                            S[:, j] = -1.0
                        continue
                    if not wrong:
                        continue
                    if self._oracle == "redirect":
                        S[wrong, j] = -1.0
                    elif self._oracle == "ambig":
                        # 다른 사람 검출이 연결 후보면 이 트랙을 뺀다
                        if S[wrong, j].max() > self.iou_threshold:
                            self._blocked.add(tid)
                            self.cut_stats["blocked_" + ("s3" if stage3 else "ambig")] += 1
                            S[:, j] = -1.0
                return S
            self.asso_func = guarded

        def _track_of(self, b, last=False):
            b = np.asarray(b[:4], float)
            for t in self.trackers:
                ref = t.last_observation[:4] if last else np.asarray(t.history[-1]).reshape(-1)[:4] if t.history else None
                if ref is not None and np.allclose(np.asarray(ref, float), b, atol=1e-3):
                    return int(t.id)
            return None

        def _u(self, *parts):
            return random.Random("|".join(map(str, (self._seed, self._frame) + parts))).random()

        def _decide_wrong(self, tid, stage):
            k = (tid, stage, "w")
            if k not in self._decided:
                cut = self._u(tid, "w") < self._r
                self.cut_stats[("blocked_" if cut else "missed_") + stage] += 1
                self._decided[k] = cut
            return self._decided[k]

        def _decide_false(self, tid, stage):
            k = (tid, stage, "f")
            if k not in self._decided:
                if self._burst:
                    if self._burst_until.get(tid, -1) >= self._frame:
                        cut = True
                    elif self._u(tid, "f") < self._f / self._burst:
                        self._burst_until[tid] = self._frame + self._burst - 1
                        cut = True
                    else:
                        cut = False
                else:
                    cut = self._u(tid, "f") < self._f
                self.cut_stats[("false_" if cut else "kept_") + stage] += 1
                self._decided[k] = cut
            return self._decided[k]

        def _decide(self, det, tid, stage):
            if self._wrong(det, tid):
                return self._decide_wrong(tid, stage)
            return self._decide_false(tid, stage)

        def _wrong(self, det, tid):
            g_t = self._last_gt.get(tid)
            g_d = self._det_gt.get(key(det))
            return g_t is not None and g_d is not None and g_d != g_t

        def _associate_high(self, original, detections, predictions, *args, **kwargs):
            self._stage1 = True
            try:
                while True:
                    res = super()._associate_high(original, detections, predictions, *args, **kwargs)
                    if self._oracle != "choice":
                        return res
                    m = np.asarray(res[0], dtype=int).reshape(-1, 2)
                    bad = [int(self.trackers[t].id) for d, t in m
                           if self._decide(detections[d], int(self.trackers[t].id), "s1")]
                    if not bad:
                        return res
                    if set(bad) <= self._blocked:      # 진전 없음 (막았는데도 다시 붙음): 무한 반복 방지
                        self.cut_stats["loop_guard"] += 1
                        return res
                    self._blocked.update(bad)          # 막힌 트랙을 빼고 다시 푼다 (정답으로 옮겨 주지 않음)
            finally:
                self._stage1 = False

        def _update_low(self, track_index, detection, prediction):
            tid = int(self.trackers[track_index].id)
            if self._oracle == "choice" and self._decide(detection, tid, "s2"):
                self._blocked.add(tid)
                self.trackers[track_index].update(None)   # 미매칭과 같게 처리
                return
            return super()._update_low(track_index, detection, prediction)

        def update(self, detections, img_info, img_size):
            f = self.frame_count + 1
            self._det_gt = {}
            self._blocked = set()
            self._frame = f
            self._decided = {}
            if self._gt is not None and len(detections) and self._gt.get(f):
                ids = [g for g, _ in self._gt[f]]
                M = iou_mat(detections[:, :4], np.stack([b for _, b in self._gt[f]]))
                r, c = linear_sum_assignment(-M)
                for i, j in zip(r, c):
                    if M[i, j] >= 0.5:
                        self._det_gt[key(detections[i])] = ids[j]
            ret = super().update(detections, img_info, img_size)
            for t in self.trackers:
                if t.time_since_update == 0 and t.last_observation.sum() >= 0:
                    g = self._det_gt.get(key(t.last_observation))
                    if g is not None:
                        self._last_gt[int(t.id)] = g
            return ret
    return CutOracle


def main():
    p = argparse.ArgumentParser()
    for k in ("repo", "code_dir", "occflow", "det_cache", "gt_root", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--sequence", required=True)
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--tag", default="", help="요약 파일 이름 꼬리표 (같은 시퀀스를 여러 작업으로 나눌 때)")
    a = p.parse_args()
    sys.path.insert(0, str(a.code_dir.resolve()))
    sys.path.insert(0, str(a.occflow.resolve()))
    import oa_sort_impl  # noqa: E402
    import oa_sort_val_runner as runner  # noqa: E402
    from occflow.config import build_config  # noqa: E402
    from occflow.integration.oa_flow import make_flow_tracker  # noqa: E402

    detections, sizes, tracker_spec = load_cache(a.det_cache / a.sequence)
    gt = load_gt(a.gt_root / a.sequence / "gt" / "gt.txt")
    base = importlib.import_module("trackers.hybrid_sort_tracker.hybrid_sort")
    kf = importlib.import_module("trackers.hybrid_sort_tracker.kalmanfilter_score_new")
    targs, tkwargs = tracker_spec
    bound = inspect.signature(base.Hybrid_Sort).bind(*targs, **tkwargs)
    bound.apply_defaults()
    bound.arguments["asso_func"] = "Height_Modulated_IoU"   # run_oa_flow.py 와 동일
    bound.arguments["use_byte"] = True
    oa_cfg = oa_sort_impl.OAConfig(tau=0.15, depth_pixels=5, gaussian=True)
    OASort = oa_sort_impl.make_oa_tracker(base, kf.KalmanFilterNew_score_new)
    Cut = make_cut_tracker(make_flow_tracker(base, kf.KalmanFilterNew_score_new, OASort))

    summary = {}
    for mode in [m for m in a.modes.split(",") if m]:
        preset, oracle, noise = parse_mode(mode)
        tracker = Cut(*bound.args, **bound.kwargs, oa_config=replace(oa_cfg, use_oao=True, use_bam=True),
                      flow_config=build_config(preset, [], None), gt=gt, oracle=oracle, noise=noise,
                      seed=a.sequence)
        rows = []
        for f, (hw, boxes) in enumerate(zip(sizes, detections), 1):
            rows.append((f, np.array(tracker.update(boxes.copy(), hw, hw), dtype=float).reshape(-1, 5)))
        out = a.output / mode
        out.mkdir(parents=True, exist_ok=True)
        mba = float(getattr(tracker.args, "min_box_area", 0))
        with (out / f"{a.sequence}.txt").open("w", encoding="utf-8") as fh:
            for f, tr in rows:
                runner.record_frame(tr, f, fh, mba)
        summary[mode] = {"cut": dict(tracker.cut_stats),
                         "relink": {k: v for k, v in tracker.oa_stats.items() if k.startswith("relink")}}
    (a.output / f"{a.sequence}{a.tag}_cut_summary.json").write_text(json.dumps(summary, indent=1))
    print(a.sequence, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
