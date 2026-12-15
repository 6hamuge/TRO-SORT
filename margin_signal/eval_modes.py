"""TrackEval(HOTA/AssA/IDF1/IDSW) + WIP(틀린 ID 지속) 비교.
  python eval_modes.py --gt_root VAL --seqmap SEQMAP --work WORK --tracker NAME=DIR ...
WIP: GT id 와 트랙 id 를 IDF1 과 같은 방식(공동 출현 수 최대 1:1 할당)으로 짝지은 뒤,
매칭된 프레임 중 짝이 아닌 트랙 id 를 단 구간(연속 프레임)의 길이 분포.
"""
import argparse, json, os, shutil, sys
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agdc import gt_match, read_mot, seqs_from


def wip(res_dir, gt_root, seqs):
    runs = []
    for s in seqs:
        frames = read_mot(os.path.join(res_dir, s + ".txt"))
        m = gt_match(frames, os.path.join(gt_root, s, "gt", "gt.txt"))
        gts = sorted({g for g in m.values()}); trs = sorted({t for t, _ in m})
        gi = {g: i for i, g in enumerate(gts)}; ti = {t: i for i, t in enumerate(trs)}
        C = np.zeros((len(gts), len(trs)))
        for (t, f), g in m.items():
            C[gi[g], ti[t]] += 1
        r, c = linear_sum_assignment(-C)
        own = {gts[i]: trs[j] for i, j in zip(r, c) if C[i, j] > 0}
        per_gt = defaultdict(list)
        for (t, f), g in m.items():
            per_gt[g].append((f, t != own.get(g)))
        for g, v in per_gt.items():
            v.sort(); run = 0; last = None
            for f, wrong in v:
                if wrong and (run and last == f - 1):
                    run += 1
                elif wrong:
                    if run: runs.append(run)
                    run = 1
                else:
                    if run: runs.append(run)
                    run = 0
                last = f
            if run: runs.append(run)
    d = np.array(runs) if runs else np.zeros(1)
    return {"wrong_frames": int(d.sum()), "runs": len(runs), "run_mean": float(d.mean()),
            "run_p90": float(np.quantile(d, 0.9)), "runs_ge_50": int((d >= 50).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_root", required=True); ap.add_argument("--seqmap", required=True)
    ap.add_argument("--work", required=True); ap.add_argument("--tracker", nargs="+", required=True)
    a = ap.parse_args()
    import trackeval
    seqs = seqs_from(a.seqmap)
    trk = dict(t.split("=", 1) for t in a.tracker)
    shutil.rmtree(a.work, ignore_errors=True)
    for s in seqs:
        os.makedirs(os.path.join(a.work, "gt", s, "gt"))
        shutil.copy(os.path.join(a.gt_root, s, "seqinfo.ini"), os.path.join(a.work, "gt", s))
        shutil.copy(os.path.join(a.gt_root, s, "gt", "gt.txt"), os.path.join(a.work, "gt", s, "gt"))
    for n, d in trk.items():
        os.makedirs(os.path.join(a.work, "trackers", n, "data"))
        for s in seqs:
            shutil.copy(os.path.join(d, s + ".txt"), os.path.join(a.work, "trackers", n, "data"))
    open(os.path.join(a.work, "seqmap.txt"), "w").write("name\n" + "\n".join(seqs) + "\n")
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=os.path.join(a.work, "gt"), TRACKERS_FOLDER=os.path.join(a.work, "trackers"),
              OUTPUT_FOLDER=os.path.join(a.work, "out"), TRACKERS_TO_EVAL=list(trk), TRACKER_SUB_FOLDER="data",
              CLASSES_TO_EVAL=["pedestrian"], BENCHMARK="DanceTrack", SPLIT_TO_EVAL="val", SKIP_SPLIT_FOL=True,
              SEQMAP_FILE=os.path.join(a.work, "seqmap.txt"), PRINT_CONFIG=False)
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=True, NUM_PARALLEL_CORES=8, PRINT_CONFIG=False, PRINT_RESULTS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False)
    ds = trackeval.datasets.MotChallenge2DBox(dc)
    res, _ = trackeval.Evaluator(ec).evaluate([ds], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(
        {"THRESHOLD": 0.5, "PRINT_CONFIG": False}), trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})])
    rep = {}
    print("%-14s %6s %6s %6s %5s %8s %6s %6s %5s" % ("tracker", "HOTA", "AssA", "IDF1", "IDSW", "wrongF", "runM", "p90", ">=50"))
    for n, d in trk.items():
        r = res[ds.get_name()][n]["COMBINED_SEQ"]["pedestrian"]
        w = wip(d, a.gt_root, seqs)
        rep[n] = {"HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])), "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
                  "IDF1": 100 * float(r["Identity"]["IDF1"]), "IDSW": int(r["CLEAR"]["IDSW"]), **w}
        x = rep[n]
        print("%-14s %6.2f %6.2f %6.2f %5d %8d %6.1f %6.0f %5d" % (n, x["HOTA"], x["AssA"], x["IDF1"], x["IDSW"],
              x["wrong_frames"], x["run_mean"], x["run_p90"], x["runs_ge_50"]))
    json.dump(rep, open(os.path.join(a.work, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
