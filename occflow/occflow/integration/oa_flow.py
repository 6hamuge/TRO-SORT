"""재현 OA-SORT 위에 가림 흐름 훅을 얹은 추적기 (OAFlowSort).

재현 코드(oa_sort_impl.py)와 같은 방식(AST 수정)으로 Hybrid-SORT update 를 다시 컴파일한다.
재현 코드 대비 추가된 것은 두 군데뿐이다.

  1) 1차 매칭 linear_assignment 직전 비용:  cost + raw - adjusted (OAO, 재현과 동일한 식)
                                            -> + 가림 흐름 보정 (hook.adjust)
  2) 'for m in unmatched_trks: update(None)' 직전:
        unmatched_dets, unmatched_trks = self._flow_recover(...)   (hook.recover)

update() 반환 직후에 ID 사후 점검(hook.audit)과 이력 갱신(hook.observe)을 한다.
모든 모듈의 효과를 0으로 둔 'null' 설정에서 출력이 재현 OA-SORT 와 완전히 같아야 한다.
"""
from __future__ import annotations

import ast

import numpy as np

from oa_sort_impl import (build_high_association, compile_method, make_oa_tracker,  # noqa: E402
                          method_ast, occlusion_aware_similarity, occlusion_coefficients)
import oa_sort_impl  # noqa: E402

# 방향별 BAM: 지금 update 중인 추적기 (KalmanBoxTracker.update 래퍼가 1단계 매칭을 알아보는 데 쓴다)
_DBAM = {"owner": None}


def _box_key(b):
    return tuple(np.round(np.asarray(b[:4], dtype=float), 2))


def edge_coverage(boxes, depth_pixels=5.0, strip=0.1, n_across=5, n_along=20):
    """boxes (N,4+) tlbr -> (N,4) 좌/우/상/하 변 안쪽 띠가 앞사람 박스 합집합에 덮인 비율.
    앞사람: 박스가 겹치고 아래 끝이 depth_pixels 보다 더 아래 (OAM 과 같은 규칙)."""
    b = np.asarray(boxes, dtype=float)[:, :4]
    n = len(b)
    cov = np.zeros((n, 4))
    if n < 2:
        return cov
    ov = ((b[:, None, 0] < b[None, :, 2]) & (b[None, :, 0] < b[:, None, 2]) &
          (b[:, None, 1] < b[None, :, 3]) & (b[None, :, 1] < b[:, None, 3]))
    front = ov & ((b[None, :, 3] - b[:, None, 3]) > depth_pixels)
    ta = (np.arange(n_across) + 0.5) / n_across * strip          # 띠 두께 방향 (0~strip)
    tl = (np.arange(n_along) + 0.5) / n_along                     # 변 길이 방향 (0~1)
    for i in np.nonzero(front.any(axis=1))[0]:
        x1, y1, x2, y2 = b[i]
        w, h = x2 - x1, y2 - y1
        F = b[front[i]]
        A, L = np.meshgrid(ta, tl, indexing="ij")
        pts = [(x1 + A * w, y1 + L * h), (x2 - A * w, y1 + L * h),      # 좌, 우
               (x1 + L * w, y1 + A * h), (x1 + L * w, y2 - A * h)]      # 상, 하
        for e, (px, py) in enumerate(pts):
            px, py = px.ravel()[:, None], py.ravel()[:, None]
            inside = ((px >= F[None, :, 0]) & (px <= F[None, :, 2]) &
                      (py >= F[None, :, 1]) & (py <= F[None, :, 3])).any(axis=1)
            cov[i, e] = inside.mean()
    return cov

from ..geometry import iou_matrix
from ..hook import OcclusionFlowHook

RECOVER_STMT = "unmatched_dets, unmatched_trks = self._flow_recover(dets, unmatched_dets, unmatched_trks)"


def build_flow_update(original):
    """oa_sort_impl.build_tracker_update 와 같은 수정 + 재연결 훅 삽입."""
    tree = method_ast(original)
    method = tree.body[0]
    high_calls = 0
    low_calls = 0
    # --- (재현 코드와 동일) 1차 매칭 -> self._associate_high, BYTE 갱신 -> self._update_low
    for node in list(ast.walk(tree)):
        if not isinstance(node, ast.Call):
            continue
        called = ast.unparse(node.func)
        if called in {"associate_4_points_with_score", "associate_4_points"}:
            node.args.insert(0, node.func)
            node.func = ast.parse("self._associate_high", mode="eval").body
            high_calls += 1
        elif (called == "self.trackers[trk_ind].update" and node.args
              and ast.unparse(node.args[0]).startswith("dets_second[")):
            node.func = ast.parse("self._update_low", mode="eval").body
            node.args.insert(0, ast.Name(id="trk_ind", ctx=ast.Load()))
            node.args.append(ast.parse("trks[trk_ind, :4]", mode="eval").body)
            low_calls += 1
    if (high_calls, low_calls) != (2, 1):
        raise RuntimeError("Hybrid-SORT update changed: found %d high / %d low hooks" % (high_calls, low_calls))

    # --- (추가) 미매칭 트랙을 missed 처리하기 직전에 재연결 훅
    spots = [i for i, st in enumerate(method.body)
             if isinstance(st, ast.For) and ast.unparse(st.iter) == "unmatched_trks"
             and "update(None)" in ast.unparse(st)]
    if len(spots) != 1:
        raise RuntimeError("Could not locate 'for m in unmatched_trks: ...update(None)' in Hybrid-SORT update.")
    method.body.insert(spots[0], ast.parse(RECOVER_STMT).body[0])
    return compile_method(tree, original)


def make_lsa_only_tracker(base, kf_class, oa_tracker_class=None):
    """ablation 용: 재현 코드의 '1차 매칭은 항상 최적 할당(linear_assignment)' 변경만 적용하고
    OAO 보정은 넣지 않은 Hybrid-SORT. (OAO 효과와 할당 경로 변경 효과를 분리하기 위함)"""
    OASort = oa_tracker_class or make_oa_tracker(base, kf_class)
    g = base.Hybrid_Sort.update.__globals__
    high_associations = {fn: build_high_association(fn)
                         for fn in (g["associate_4_points_with_score"], g["associate_4_points"])}

    class LSAOnlySort(OASort):
        def _associate_high(self, original, detections, predictions, *args, **kwargs):
            if not len(detections) or not len(predictions):
                return original(detections, predictions, *args, **kwargs)
            self.oa_stats["lsa_solver_calls"] += 1
            return high_associations[original](detections, predictions, *args, **kwargs,
                                               oa_adjust_cost=lambda cost: cost)

    return LSAOnlySort


def make_bam_full_tracker(base, kf_class):
    """논문 식 (10) 해석 변형: BAM 을 관측 5차원 전체(신뢰도 항 포함)에 적용.
    재현 코드는 신뢰도 항(index 3)을 빼고 [x, y, area, aspect] 에만 적용한다."""
    import oa_sort_impl

    def damp_all(residual, weight):
        if residual.shape[0] != 5:
            raise RuntimeError("Expected the 5D Hybrid-SORT measurement, got %s." % (residual.shape,))
        residual *= weight

    original = oa_sort_impl.damp_geometry_residual
    oa_sort_impl.damp_geometry_residual = damp_all      # make_oa_tracker 가 컴파일 시점에 이 이름을 읽는다
    try:
        return oa_sort_impl.make_oa_tracker(base, kf_class)
    finally:
        oa_sort_impl.damp_geometry_residual = original


def make_gate_on_adjusted_tracker(base, kf_class, oa_tracker_class):
    """논문 식 (8) 해석 변형: Cost = 1 - S 이므로 최종 매칭 승인(gate)도 보정 유사도 S 로 판정.
    재현 코드는 비용에는 S 를 쓰고 승인은 원래 HMIoU 로 한다."""
    g = base.Hybrid_Sort.update.__globals__
    high_associations = {fn: build_high_association(fn)
                         for fn in (g["associate_4_points_with_score"], g["associate_4_points"])}

    class GateOnAdjusted(oa_tracker_class):
        def _associate_high(self, original, detections, predictions, *args, **kwargs):
            config = self.oa_config
            if not config.use_oao or config.tau == 0 or not len(detections) or not len(predictions):
                return super()._associate_high(original, detections, predictions, *args, **kwargs)
            coefficients = occlusion_coefficients(predictions[:, :4], self.image_hw, config)
            raw = self.asso_func(detections, predictions)
            adjusted = occlusion_aware_similarity(raw, coefficients, config.tau)
            self.oa_stats["predicted_occluded_tracks"] += int(np.count_nonzero(coefficients))
            self.oa_stats["oao_solver_calls"] += 1
            args = list(args)
            # (iou_threshold, lt, rt, lb, rb, previous_obs, vdc_weight, iou_type, args)
            if len(args) < 8 or args[7] is not self.asso_func:
                raise RuntimeError("Unexpected stage-1 association signature.")
            args[7] = lambda d, t: adjusted
            return high_associations[original](detections, predictions, *args, **kwargs,
                                               oa_adjust_cost=lambda cost: cost)

    return GateOnAdjusted


def make_flow_tracker(base, kf_class, oa_tracker_class=None):
    OASort = oa_tracker_class or make_oa_tracker(base, kf_class)
    flow_update = build_flow_update(base.Hybrid_Sort.update)
    g = base.Hybrid_Sort.update.__globals__
    high_associations = {fn: build_high_association(fn)
                         for fn in (g["associate_4_points_with_score"], g["associate_4_points"])}

    # ---- 방향별 BAM 준비: 원래 track update 를 '보정 z 를 끼울 수 있는' kf update 로 다시 컴파일
    KBT_cls = flow_update.__globals__["KalmanBoxTracker"]
    to_z = flow_update.__globals__["convert_bbox_to_z"]
    raw_track_update = getattr(KBT_cls, "_dbam_raw_update", KBT_cls.update)
    kf_bam_update = oa_sort_impl.build_kf_update(kf_class.update)
    z_override = {}

    def dbam_kf_update(kf, z, oa_weight=None):
        zz = z_override.pop(id(kf), None)
        return kf_bam_update(kf, z if zz is None else zz, oa_weight=oa_weight)

    dbam_track_update = oa_sort_impl.build_track_update(raw_track_update, dbam_kf_update)
    spatial_hmiou = base.ASSO_FUNCS["Height_Modulated_IoU"]

    if not hasattr(KBT_cls, "_dbam_raw_update"):
        def update_wrapper(trk, bbox, *a, **k):
            owner = _DBAM["owner"]
            if owner is not None and bbox is not None and (_box_key(bbox), id(trk)) in owner._dbam_s1:
                owner._dbam_apply(trk, bbox)
                return dbam_track_update(trk, bbox, oa_weight=1.0)
            return raw_track_update(trk, bbox, *a, **k)
        KBT_cls._dbam_raw_update = raw_track_update
        KBT_cls.update = update_wrapper

    class OAFlowSort(OASort):
        def __init__(self, *args, flow_config, **kwargs):
            super().__init__(*args, **kwargs)
            self.flow_config = flow_config
            self.flow_hook = (OcclusionFlowHook(flow_config.flow, flow_config.recovery, flow_config.audit)
                              if flow_config.any_enabled else None)
            self.flow_assoc_logs = []
            self.flow_events = []
            self._flow_recovered = set()
            # 온라인 재연결 상태: tid -> 최근 관측 {frame: tlbr}, 마지막 관측 때 접촉 여부, 삭제된 트랙
            self._rl_obs = {}
            self._rl_contact = {}
            self._rl_grave = {}
            self._dbam_cov = {}
            self._dbam_s1 = set()

        # ------------------------------------------------------------ update
        def update(self, detections, img_info, img_size):
            self.image_hw = img_info[:2]
            self._flow_recovered = set()
            before = list(self.trackers)
            dcfg = self.flow_config.dbam
            if dcfg.enable:
                d = np.asarray(detections, dtype=np.float32)
                d = d[d[:, 4] > 0.1] if len(d) else d.reshape(0, 5)
                cov = (np.zeros((len(d), 4)) if dcfg.null else
                       edge_coverage(d, dcfg.depth_pixels, dcfg.strip))
                self._dbam_cov = {_box_key(b): c for b, c in zip(d, cov)}
                self._dbam_s1 = set()
                _DBAM["owner"] = self
                try:
                    tracks = flow_update(self, detections, img_info, img_size)
                finally:
                    _DBAM["owner"] = None
            else:
                tracks = flow_update(self, detections, img_info, img_size)
            if self.flow_config.relink.enable:
                self._relink_record(before)
            # ---- 아래 BAM 기록은 oa_sort_impl.OASort.update 와 동일 ----
            if self.oa_config.use_bam:
                observed = [track for track in self.trackers if track.time_since_update == 0
                            and track.last_observation[4] >= 0]
                boxes = [track.last_observation[:4] for track in observed]
                coefficients = occlusion_coefficients(boxes, self.image_hw, self.oa_config)
                for track, coefficient in zip(observed, coefficients):
                    track.oa_last_observed = float(coefficient)
                self.oa_stats["observed_occluded_tracks"] += int(np.count_nonzero(coefficients))
            # ---- 추가: ID 사후 점검 + 이력 갱신 ----
            if self.flow_hook is not None:
                tracks = self._flow_post(tracks)
            return tracks

        # --------------------------------------------------- 1) 비용 보정
        def _associate_high(self, original, detections, predictions, *args, **kwargs):
            hook = self.flow_hook
            if hook is None or not hook.cfg.enable or not len(detections) or not len(predictions):
                result = super()._associate_high(original, detections, predictions, *args, **kwargs)
                dcfg = self.flow_config.dbam
                if dcfg.enable and "1" in dcfg.stages:
                    m = np.asarray(result[0]).reshape(-1, 2)
                    self._dbam_s1 = {(_box_key(detections[int(di)]), id(self.trackers[int(ti)])) for di, ti in m}
                return result
            config = self.oa_config
            raw = self.asso_func(detections, predictions)          # (det, trk) HMIoU
            use_oao = config.use_oao and config.tau != 0
            if use_oao:
                coefficients = occlusion_coefficients(predictions[:, :4], self.image_hw, config)
                adjusted = occlusion_aware_similarity(raw, coefficients, config.tau)
                self.oa_stats["predicted_occluded_tracks"] += int(np.count_nonzero(coefficients))
            frame = int(self.frame_count)
            track_ids = [int(t.id) for t in self.trackers]
            if len(track_ids) != len(predictions):
                raise RuntimeError("tracker list and prediction rows are misaligned")
            valid_t = (np.asarray(raw) >= self.iou_threshold).T     # 원래 최종 gate 와 동일
            box = {}

            def adjust_cost(cost):
                if cost.shape != raw.shape:
                    raise RuntimeError("Unexpected shape of the stage-1 assignment matrix.")
                if use_oao:
                    self.oa_stats["oao_solver_calls"] += 1
                    cost = cost + raw - adjusted                    # 재현 OAO 와 같은 식/순서
                out_t, logs = hook.adjust(frame, track_ids, predictions[:, :4], detections[:, :4],
                                          cost.T, valid_t)
                box["logs"] = logs
                return out_t.T

            result = high_associations[original](detections, predictions, *args, **kwargs,
                                                 oa_adjust_cost=adjust_cost)
            logs = box.get("logs", [])
            if logs:
                matches = np.asarray(result[0]).reshape(-1, 2)
                chosen = {(int(d), int(t)) for d, t in matches}
                for lg in logs:
                    lg["chosen"] = int((lg["det_idx"], lg["row"]) in chosen)
                    lg["track_id"] += 1          # MOT 출력 ID 기준으로 기록
                    lg["partner_id"] += 1
                self.flow_assoc_logs.extend(logs)
            return result

        # ------------------------------------------------- 방향별 BAM
        def _dbam_apply(self, trk, bbox):
            """bbox 의 변별 덮임으로 보정한 z 를 다음 kf update 에 끼운다. 반환: 적용 여부."""
            c = self._dbam_cov.get(_box_key(bbox))
            st = self.oa_stats
            if c is None:
                st["dbam_nokey"] += 1
                return False
            if not np.any(c > 0):
                return False
            p = np.asarray(trk.get_state(), dtype=float).reshape(-1)[:4]
            d = np.asarray(bbox[:4], dtype=float)
            # 좌(x1) 우(x2) 상(y1) 하(y2)
            q = np.array([c[0] * p[0] + (1 - c[0]) * d[0], c[2] * p[1] + (1 - c[2]) * d[1],
                          c[1] * p[2] + (1 - c[1]) * d[2], c[3] * p[3] + (1 - c[3]) * d[3]])
            if q[2] - q[0] <= 1 or q[3] - q[1] <= 1:
                st["dbam_degenerate"] += 1
                return False
            z_override[id(trk.kf)] = to_z(np.r_[q, bbox[4]])
            st["dbam_applied"] += 1
            st["dbam_cov_sum_x1000"] += int(round(1000 * float(np.mean(c))))
            return True

        def _update_low(self, track_index, detection, prediction):
            dcfg = self.flow_config.dbam
            if not dcfg.enable:
                return super()._update_low(track_index, detection, prediction)
            track = self.trackers[track_index]
            if self.oa_config.use_bam:
                sim = float(np.clip(spatial_hmiou(detection[None, :4], prediction[None, :4])[0, 0], 0, 1))
                w = sim * (1 - getattr(track, "oa_last_observed", 0.0)) if dcfg.null else sim
                self.oa_stats["bam_updates"] += 1
                if w < 1:
                    self.oa_stats["bam_damped_updates"] += 1
            else:
                w = 1.0
            if "2" in dcfg.stages:
                if self._dbam_apply(track, detection):
                    self.oa_stats["dbam_applied_s2"] += 1
            dbam_track_update(track, detection, oa_weight=float(w))

        # ----------------------------------------------------- 2) 재연결
        def _flow_recover(self, dets, unmatched_dets, unmatched_trks):
            unmatched_dets, unmatched_trks = self._flow_recover_hook(dets, unmatched_dets, unmatched_trks)
            if self.flow_config.relink.enable:
                unmatched_dets, unmatched_trks = self._relink(dets, unmatched_dets, unmatched_trks)
            return unmatched_dets, unmatched_trks

        # ------------------------------------------------ 2b) 온라인 재연결
        def _relink_record(self, before):
            """프레임 끝: 관측된 트랙의 박스·접촉 여부 기록, 삭제된 트랙은 묘지로."""
            cfg = self.flow_config.relink
            f = int(self.frame_count)
            alive = {id(t) for t in self.trackers}
            alive_tid = {int(t.id) for t in self.trackers}
            for t in before:      # inlist_fresh 로 교체된 트랙(같은 ID 가 살아 있음)은 묘지로 보내지 않는다
                if id(t) not in alive and int(t.id) in self._rl_obs and int(t.id) not in alive_tid:
                    self._rl_grave[int(t.id)] = t
            obs = [(int(t.id), np.asarray(t.last_observation[:4], dtype=float)) for t in self.trackers
                   if t.time_since_update == 0 and t.last_observation.sum() >= 0]
            if obs:
                B = np.stack([b for _, b in obs])
                M = iou_matrix(B, B)
                np.fill_diagonal(M, 0)
                for k, (tid, b) in enumerate(obs):
                    h = self._rl_obs.setdefault(tid, {})
                    h[f] = b
                    for old in sorted(h)[:-max(cfg.vel_len, 1)]:   # 최근 관측 vel_len 개만 유지
                        del h[old]
                    self._rl_contact[tid] = bool(M[k].max() >= cfg.contact_iou) if len(obs) > 1 else False
            for tid in list(self._rl_grave):
                if f - max(self._rl_obs[tid]) > cfg.memory:
                    del self._rl_grave[tid]
            alive_ids = {int(t.id) for t in self.trackers}
            for tid in list(self._rl_obs):          # 살아 있지도, 묘지에도 없는 트랙 정리
                if tid not in self._rl_grave and tid not in alive_ids:
                    self._rl_obs.pop(tid)
                    self._rl_contact.pop(tid, None)

        def _relink_cost(self, tid, det, f):
            cfg = self.flow_config.relink
            h = self._rl_obs[tid]
            last = max(h)
            fs = sorted(h)[-cfg.vel_len:]
            c = np.array([[(h[x][0] + h[x][2]) / 2, (h[x][1] + h[x][3]) / 2] for x in fs])
            hh = h[last][3] - h[last][1]
            v = (c[-1] - c[0]) / max(fs[-1] - fs[0], 1) if len(fs) >= 2 else np.zeros(2)
            p = c[-1] + v * min(f - last, cfg.max_extrap)
            nh = det[3] - det[1]
            motion = np.hypot((det[0] + det[2]) / 2 - p[0], (det[1] + det[3]) / 2 - p[1]) / max(hh, 1e-6)
            return float(motion + cfg.lam * abs(np.log(max(nh, 1e-6) / max(hh, 1e-6))))

        def _relink(self, dets, unmatched_dets, unmatched_trks):
            """새 트랙이 될 검출을, 다른 사람과 겹친 채 놓친 트랙(목록 안 / 묘지)과 c_real 규칙으로 잇는다."""
            cfg = self.flow_config.relink
            st = self.oa_stats
            ud = np.asarray(unmatched_dets, dtype=int).reshape(-1)
            ut = np.asarray(unmatched_trks, dtype=int).reshape(-1)
            if not len(ud):
                return unmatched_dets, unmatched_trks
            f = int(self.frame_count)
            cands = []                                  # (tid, 'in'|'grave', tracker index or None)
            if cfg.use_inlist:
                for i in ut:
                    tid = int(self.trackers[i].id)
                    if tid in self._rl_obs and self._rl_contact.get(tid) and f - max(self._rl_obs[tid]) <= cfg.memory:
                        cands.append((tid, "in", int(i)))
            if cfg.use_grave:
                for tid in self._rl_grave:
                    if self._rl_contact.get(tid) and f - max(self._rl_obs[tid]) <= cfg.memory:
                        cands.append((tid, "grave", None))
            if not cands:
                return unmatched_dets, unmatched_trks
            st["relink_dets_considered"] += len(ud)
            C = np.array([[self._relink_cost(tid, dets[d, :4], f) for tid, _, _ in cands] for d in ud])
            order = np.argsort(C.min(axis=1), kind="stable")
            used, rm_d, rm_t = set(), [], []
            KBT = flow_update.__globals__["KalmanBoxTracker"]
            for r in order:
                row = [(C[r, c], c) for c in range(len(cands)) if c not in used]
                if not row:
                    break
                row.sort()
                gap = row[1][0] - row[0][0] if len(row) > 1 else np.inf
                if row[0][0] > cfg.max_cost or gap < cfg.margin:
                    st["relink_abstain"] += 1
                    continue
                c = row[0][1]
                tid, kind, ti = cands[c]
                di = int(ud[r])
                if kind == "in" and cfg.inlist_fresh:
                    trk = KBT(dets[di, :], delta_t=self.delta_t, args=self.args)
                    trk.id = tid
                    self.trackers[ti] = trk               # 같은 자리에서 교체 -> 인덱스 유지
                    rm_t.append(ti)
                elif kind == "in":
                    self.trackers[ti].update(dets[di, :])
                    rm_t.append(ti)
                else:
                    trk = KBT(dets[di, :], delta_t=self.delta_t, args=self.args)
                    trk.id = tid
                    self.trackers.append(trk)
                    del self._rl_grave[tid]
                used.add(c)
                rm_d.append(di)
                st["relink_" + kind] += 1
                self.flow_events.append(dict(frame=f, event="relink_" + kind, track_id=tid + 1, other_id=-1,
                                             value=float(row[0][0]), lost_frames=f - max(self._rl_obs[tid]),
                                             start_frame=-1))
            if not rm_d:
                return unmatched_dets, unmatched_trks
            # 원래 순서 유지 (setdiff1d 는 정렬해서 새 트랙 생성 순서를 바꾼다)
            return (np.array([x for x in ud if x not in rm_d], dtype=int),
                    np.array([x for x in ut if x not in rm_t], dtype=int))

        def _flow_recover_hook(self, dets, unmatched_dets, unmatched_trks):
            hook = self.flow_hook
            if hook is None or not hook.rec.enable:
                return unmatched_dets, unmatched_trks
            ud = np.asarray(unmatched_dets, dtype=int).reshape(-1)
            ut = np.asarray(unmatched_trks, dtype=int).reshape(-1)
            if not len(ud) or not len(ut):
                return unmatched_dets, unmatched_trks
            matched_boxes = {int(t.id): np.asarray(t.last_observation[:4], dtype=float)
                             for t in self.trackers
                             if t.time_since_update == 0 and t.last_observation.sum() >= 0}
            cand = [int(i) for i in ut if self.trackers[i].last_observation.sum() >= 0]
            lost = [(int(self.trackers[i].id), np.asarray(self.trackers[i].last_observation[:4], dtype=float),
                     int(self.trackers[i].time_since_update)) for i in cand]
            res = hook.recover(int(self.frame_count), lost, dets[ud, :4], matched_boxes)
            if not res:
                return unmatched_dets, unmatched_trks
            rm_d, rm_t = [], []
            for a, b, m in res:
                ti, di = cand[a], int(ud[b])
                trk = self.trackers[ti]
                partner = hook.histories[int(trk.id)].partner_id
                self.flow_events.append(dict(frame=int(self.frame_count), event="recover",
                                             track_id=int(trk.id) + 1, other_id=int(partner) + 1,
                                             value=float(m), lost_frames=int(trk.time_since_update),
                                             start_frame=-1))
                trk.update(dets[di, :])
                self._flow_recovered.add(int(trk.id))
                rm_d.append(di)
                rm_t.append(ti)
            return (np.setdiff1d(ud, np.asarray(rm_d, dtype=int)),
                    np.setdiff1d(ut, np.asarray(rm_t, dtype=int)))

        # ------------------------------------------- 3) 사후 점검 + 4) 이력
        def _flow_observations(self):
            obs = []
            for t in self.trackers:
                lo = t.last_observation
                if t.time_since_update != 0 or lo.sum() < 0:
                    continue
                cfg = self.flow_hook.cfg
                trusted = (lo[4] > cfg.trust_min_score and t.hits >= cfg.trust_min_hits
                           and int(t.id) not in self._flow_recovered)
                obs.append((int(t.id), np.asarray(lo[:4], dtype=float), bool(trusted)))
            return obs

        def _flow_post(self, tracks):
            hook = self.flow_hook
            frame = int(self.frame_count)
            if hook.aud.enable:
                mb = {tid: b for tid, b, ok in self._flow_observations() if ok}
                for a, b, start, cur, swp in hook.audit(frame, mb):
                    ta = next((t for t in self.trackers if int(t.id) == a), None)
                    tb = next((t for t in self.trackers if int(t.id) == b), None)
                    if ta is None or tb is None:
                        continue
                    ta.id, tb.id = b, a
                    if len(tracks):
                        col = tracks[:, 4].copy()
                        tracks[col == a + 1, 4] = b + 1
                        tracks[col == b + 1, 4] = a + 1
                    self.flow_events.append(dict(frame=frame, event="audit_swap", track_id=a + 1,
                                                 other_id=b + 1, value=float(cur - swp),
                                                 lost_frames=-1, start_frame=int(start)))
            hook.observe(frame, self._flow_observations())
            hook.prune([int(t.id) for t in self.trackers])
            return tracks

    return OAFlowSort
