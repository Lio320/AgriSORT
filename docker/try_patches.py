"""Scores of the released code, of each patch alone and of several together.

Usage: try_patches.py [--settings]. Needs the data in DATA_DIR (default /data).
The detector runs once for each sequence; its detections are kept in OUT_DIR.
--settings: also other detector thresholds.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate import evaluate
from patching import working_copy
from run_demo import LENGTHS, METRICS, PAPER

DATA = Path(os.environ.get("DATA_DIR", "/data"))
TABLE = PAPER[("optical_flow", "affine")]


def run(out, name, numbers, threshold=0.3):
    """Track the four sequences, print the scores, return them."""
    folder = out / name
    folder.mkdir(exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        tree = working_copy(Path(tmp) / "code", numbers)
        for number, sequence in enumerate(LENGTHS, 1):
            command = [sys.executable, str(Path(__file__).with_name("stored_detector.py")),
                       str(out / f"detections_{sequence}.npz"), "-v", "",
                       "-s", f"{DATA}/Dataset/{sequence}/Images/", "-w", str(DATA / "best.pt"),
                       "--conf-thres", str(threshold)]
            subprocess.run(command, cwd=tree, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=3000)
            results[sequence] = folder / f"{sequence}.txt"
            shutil.copy(tree / f"runs/track{number}/agriSORT.txt", results[sequence])
    scores = evaluate(DATA / "Dataset", results, LENGTHS)
    print(f"[patches] {name}")
    for sequence, score in scores.items():
        text = "  ".join(f"{m} {score[m]:6.2f} ({score[m] - p:+7.2f})"
                         for m, p in zip(METRICS, TABLE[sequence]))
        rest = " ".join(f"{k}={score[k]}" for k in ("FP", "FN", "IDs", "IDFP", "IDFN"))
        print(f"    {sequence:10}{text}  {rest}", flush=True)
    return scores


def main():
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="agrisort_"))
    print("In brackets: difference from Table II, in points")
    for name, numbers in (("released", ""), ("patch_1", "1"), ("patch_2", "2"), ("patch_3", "3"),
                          ("patch_4", "4"), ("patch_5", "5"), ("patches_1_2", "12"),
                          ("patches_3_4_5", "345"), ("patches_all", "12345")):
        run(out, name, list(numbers))
    if "--settings" in sys.argv:
        for threshold in (0.1, 0.2, 0.4, 0.5, 0.6, 0.7):
            for name, numbers in (("released", ""), ("patches_1_2", "12"), ("patches_all", "12345")):
                run(out, f"{name}_conf{threshold}", list(numbers), threshold)


if __name__ == "__main__":
    main()
