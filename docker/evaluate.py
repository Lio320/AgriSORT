"""Evaluate MOT result files with the official TrackEval (third-party tool)."""
import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/opt/TrackEval")
import trackeval  # noqa: E402


def shift_frames(source, target, offset):
    """Copy a MOT file adding offset to the frame numbers."""
    with open(source) as src, open(target, "w") as dst:
        for line in src:
            frame, rest = line.split(",", 1)
            dst.write(f"{int(frame) + offset},{rest}")


def evaluate(gt_root, results, lengths):
    """Return {sequence: metrics} for results {sequence: MOT file}."""
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "trackers" / "tracker" / "data"
        data.mkdir(parents=True)
        for sequence, path in results.items():
            shutil.copy(path, data / f"{sequence}.txt")
        dataset = trackeval.datasets.MotChallenge2DBox({
            "GT_FOLDER": str(gt_root),
            "TRACKERS_FOLDER": str(Path(tmp) / "trackers"),
            "OUTPUT_FOLDER": tmp,
            "TRACKERS_TO_EVAL": ["tracker"],
            "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": {s: lengths[s] for s in results},
            "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
            "DO_PREPROC": False,
            "PRINT_CONFIG": False,
        })
        evaluator = trackeval.Evaluator({
            "PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
            "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
            "BREAK_ON_ERROR": True, "LOG_ON_ERROR": None,
        })
        quiet = {"PRINT_CONFIG": False}
        with contextlib.redirect_stdout(io.StringIO()):
            res, _ = evaluator.evaluate([dataset], [
                trackeval.metrics.HOTA(quiet), trackeval.metrics.CLEAR(quiet),
                trackeval.metrics.Identity(quiet)])
    out = {}
    for sequence in results:
        r = res["MotChallenge2DBox"]["tracker"][sequence]["pedestrian"]
        out[sequence] = {
            "MOTA": 100 * r["CLEAR"]["MOTA"], "IDF1": 100 * r["Identity"]["IDF1"],
            "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
            "FP": int(r["CLEAR"]["CLR_FP"]), "FN": int(r["CLEAR"]["CLR_FN"]),
            "IDs": int(r["CLEAR"]["IDSW"]), "MT": int(r["CLEAR"]["MT"]),
            "ML": int(r["CLEAR"]["ML"]),
            "IDFP": int(r["Identity"]["IDFP"]), "IDFN": int(r["Identity"]["IDFN"]),
            "GT": int(r["CLEAR"]["CLR_TP"] + r["CLEAR"]["CLR_FN"]),
        }
    return out
