"""시퀀스별 HOTA/AssA/IDF1/IDSW 로 A 대비 쌍대 검정 (부호 검정 + 부트스트랩 95% CI).
  python paired_test.py --work EVAL_WORK(eval_modes.py 결과 폴더) --base A --cmp r5_d5 r5_d7 ...
"""
import argparse, json, os
from math import comb
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--base", default="A")
    ap.add_argument("--cmp", nargs="+", required=True)
    a = ap.parse_args()
    import trackeval
    names = [a.base] + a.cmp
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=os.path.join(a.work, "gt"), TRACKERS_FOLDER=os.path.join(a.work, "trackers"),
              OUTPUT_FOLDER=os.path.join(a.work, "out"), TRACKERS_TO_EVAL=names, TRACKER_SUB_FOLDER="data",
              CLASSES_TO_EVAL=["pedestrian"], BENCHMARK="DanceTrack", SPLIT_TO_EVAL="val", SKIP_SPLIT_FOL=True,
              SEQMAP_FILE=os.path.join(a.work, "seqmap.txt"), PRINT_CONFIG=False)
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=True, NUM_PARALLEL_CORES=8, PRINT_CONFIG=False, PRINT_RESULTS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False)
    ds = trackeval.datasets.MotChallenge2DBox(dc)
    res, _ = trackeval.Evaluator(ec).evaluate([ds], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(
        {"THRESHOLD": 0.5, "PRINT_CONFIG": False}), trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})])
    R = res[ds.get_name()]
    seqs = sorted(k for k in R[a.base] if k != "COMBINED_SEQ")
    def get(n, s):
        r = R[n][s]["pedestrian"]
        return {"HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])), "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
                "IDF1": 100 * float(r["Identity"]["IDF1"]), "IDSW": float(r["CLEAR"]["IDSW"])}
    per = {n: {s: get(n, s) for s in seqs} for n in names}
    rng = np.random.default_rng(0); out = {"per_seq": per, "tests": {}}
    for n in a.cmp:
        out["tests"][n] = {}
        for m in ["HOTA", "AssA", "IDF1", "IDSW"]:
            d = np.array([per[n][s][m] - per[a.base][s][m] for s in seqs])
            up = int((d > 1e-9).sum()); dn = int((d < -1e-9).sum()); k = up + dn
            p = min(1.0, 2 * sum(comb(k, i) for i in range(min(up, dn) + 1)) / 2 ** k) if k else 1.0
            bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
            out["tests"][n][m] = {"mean_diff": float(d.mean()), "up": up, "down": dn, "tie": len(d) - k,
                                  "sign_p": p, "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                  "max_abs": float(np.abs(d).max())}
            t = out["tests"][n][m]
            print("%-12s %-5s diff=%+.3f  up/down/tie=%d/%d/%d  sign_p=%.3f  CI95=[%+.3f,%+.3f]  max|d|=%.2f" % (
                n, m, t["mean_diff"], up, dn, t["tie"], p, *t["ci95"], t["max_abs"]))
    json.dump(out, open(os.path.join(a.work, "paired_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
