"""ByteTrack / OC-SORT / DeepSORT 를 우리 실험과 같은 검출 캐시로 다시 돌린다.

검출기(YOLOX, conf 0.1)와 출력 형식(min_box_area 100)은 OA-SORT 실험과 같고, 연결 방법만 다르다.
추적기 코드는 HybridSORT 저장소에 들어 있는 원본을 그대로 쓴다.

  python run_baselines.py --repo /root/occ/HybridSORT --det_cache DIR --images DIR \
      --out DIR --tracker byte|ocsort|deepsort [--seqs a,b,...]
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def load_cache(folder: Path):
    data = np.load(folder / "detections.npz")
    splits = np.cumsum(data["counts"])[:-1]
    dets = [d.astype(np.float32) for d in np.split(data["boxes"], splits)]
    sizes = [tuple(int(v) for v in s) for s in data["sizes"]]
    return dets, sizes


def write_rows(f, frame, tracks, min_box_area=100.0):
    for x1, y1, x2, y2, tid in tracks:
        w, h = x2 - x1, y2 - y1
        if not np.isfinite([x1, y1, x2, y2, tid]).all() or w <= 0 or h <= 0 or w * h <= min_box_area:
            continue
        f.write(f"{frame},{int(tid)},{x1:.4f},{y1:.4f},{w:.4f},{h:.4f},1,-1,-1,-1\n")


def make_tracker(name, repo):
    # 각 논문의 DanceTrack 기본 설정 (HybridSORT utils/args.py 기본값과 같음)
    if name == "byte":
        from trackers.byte_tracker.byte_tracker import BYTETracker
        args = SimpleNamespace(track_thresh=0.6, track_buffer=30, match_thresh=0.9, mot20=False, asso="iou")
        return BYTETracker(args, frame_rate=30)
    if name == "ocsort":
        from trackers.ocsort_tracker.ocsort import OCSort
        return OCSort(det_thresh=0.6, iou_threshold=0.3, asso_func="iou", delta_t=3, inertia=0.2, use_byte=False)
    if name == "deepsort":
        from trackers.deepsort_tracker.deepsort import DeepSort
        args = SimpleNamespace(asso="iou", match_thresh=0.9, dataset="dancetrack")
        return DeepSort(str(repo / "pretrained/googlenet_part8_all_xavier_ckpt_56.h5"), args=args)
    if name == "deepsort_bt":
        # ByteTrack 저장소의 DeepSORT (DanceTrack 논문 표의 DeepSORT): 같은 추적 로직, ReID 만
        # deep_sort_pytorch 의 ckpt.t7 (Market-1501 학습 CNN) 로 바꾼다.
        from trackers.deepsort_tracker.deepsort import DeepSort
        from trackers.deepsort_tracker.reid_model import Extractor
        args = SimpleNamespace(asso="iou", match_thresh=0.9, dataset="dancetrack")
        trk = DeepSort(str(repo / "pretrained/googlenet_part8_all_xavier_ckpt_56.h5"), args=args)
        trk.extractor = Extractor(str(repo / "pretrained/ckpt.t7"), use_cuda=True)
        return trk
    raise ValueError(name)


def features_bt(trk, tlwh, img):
    """ByteTrack deepsort.py 의 _get_features 와 같다: 원본 BGR 이미지에서 잘라 Extractor 에 넣는다."""
    crops = []
    for box in tlwh:
        x1, y1, x2, y2 = trk._tlwh_to_xyxy(box)
        crops.append(img[y1:y2, x1:x2])
    return trk.extractor(crops) if crops else np.array([])


def step_deepsort(trk, boxes, img, bt=False):
    """DeepSort.update 와 같은 처리. 원본은 torch 텐서와 고정 경로 이미지를 받아서, 그 부분만 바꿨다."""
    from trackers.deepsort_tracker.detection import Detection
    trk.height, trk.width = img.shape[:2]
    conf = boxes[:, 4]
    tlwh = trk._xyxy_to_tlwh_array(boxes[:, :4].copy())
    keep = conf > trk.min_confidence
    tlwh, conf = tlwh[keep], conf[keep]
    if not len(tlwh):
        feats = np.zeros((0, 1))
    else:
        feats = features_bt(trk, tlwh, img) if bt else trk._get_features(tlwh, img)
    dets = [Detection(tlwh[i], c, feats[i]) for i, c in enumerate(conf)]
    trk.tracker.predict()
    trk.tracker.update(dets, np.zeros((len(dets),)))
    out = []
    for t in trk.tracker.tracks:
        if not t.is_confirmed() or t.time_since_update > 1:
            continue
        x1, y1, x2, y2 = trk._tlwh_to_xyxy_noclip(t.to_tlwh())
        out.append([x1, y1, x2, y2, t.track_id])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--det_cache", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True, help="시퀀스별 img1 폴더가 있는 루트 (DeepSORT 용)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tracker", required=True, choices=["byte", "ocsort", "deepsort", "deepsort_bt"])
    p.add_argument("--seqs", default="")
    a = p.parse_args()

    sys.path.insert(0, str(a.repo))
    os.chdir(a.repo)
    import cv2

    seqs = a.seqs.split(",") if a.seqs else sorted(x.name for x in a.det_cache.iterdir() if x.is_dir())
    a.out.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        dst = a.out / f"{seq}.txt"
        if dst.is_file():
            continue
        dets, sizes = load_cache(a.det_cache / seq)
        trk = make_tracker(a.tracker, a.repo)
        ds = a.tracker.startswith("deepsort")
        frames = sorted((a.images / seq / "img1").iterdir()) if ds else None
        tmp = dst.with_suffix(".tmp")
        with tmp.open("w") as f:
            for i, (boxes, hw) in enumerate(zip(dets, sizes), 1):
                b = boxes.copy()
                if ds:
                    tracks = step_deepsort(trk, b, cv2.imread(str(frames[i - 1])), bt=a.tracker == "deepsort_bt")
                elif a.tracker == "byte":
                    tracks = [[*t.tlbr, t.track_id] for t in trk.update(b, hw, hw)]
                else:
                    tracks = np.asarray(trk.update(b, hw, hw), dtype=float).reshape(-1, 5)
                write_rows(f, i, tracks)
        tmp.rename(dst)
        print(a.tracker, seq, "done", flush=True)


if __name__ == "__main__":
    main()
