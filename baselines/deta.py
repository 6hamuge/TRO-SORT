"""eval_modes.py 가 만든 작업 폴더를 다시 채점해서 DetA, MOTA 를 뽑는다."""
import json, os, sys
import numpy as np
import trackeval
work = sys.argv[1]
trk = sorted(os.listdir(os.path.join(work, "trackers")))
dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
dc.update(GT_FOLDER=os.path.join(work, "gt"), TRACKERS_FOLDER=os.path.join(work, "trackers"),
          OUTPUT_FOLDER=os.path.join(work, "out"), TRACKERS_TO_EVAL=trk, TRACKER_SUB_FOLDER="data",
          CLASSES_TO_EVAL=["pedestrian"], BENCHMARK="DanceTrack", SPLIT_TO_EVAL="val", SKIP_SPLIT_FOL=True,
          SEQMAP_FILE=os.path.join(work, "seqmap.txt"), PRINT_CONFIG=False)
ec = trackeval.Evaluator.get_default_eval_config()
ec.update(USE_PARALLEL=True, NUM_PARALLEL_CORES=8, PRINT_CONFIG=False, PRINT_RESULTS=False,
          OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False)
ds = trackeval.datasets.MotChallenge2DBox(dc)
res, _ = trackeval.Evaluator(ec).evaluate([ds], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False})])
out = {}
for n in trk:
    r = res[ds.get_name()][n]["COMBINED_SEQ"]["pedestrian"]
    out[n] = {"DetA": 100 * float(np.mean(r["HOTA"]["DetA"])), "MOTA": 100 * float(r["CLEAR"]["MOTA"])}
    print("%-14s DetA %.2f MOTA %.2f" % (n, out[n]["DetA"], out[n]["MOTA"]))
json.dump(out, open(os.path.join(work, "deta.json"), "w"), indent=2)
