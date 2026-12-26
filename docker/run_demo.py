"""Run agriSORT.py on the authors' sequences and compare the scores with the paper.

Default: Table II (AgriSORT rows). --sort adds the official SORT with the same
detector, --all also the variants of Table III. Environment:
  DATA_DIR  data folder (default /data)
  OUT_DIR   folder for the result files (default: a temporary folder)
  PATCHES   changes of docker/patches to apply to a copy of the code: "all" or
            numbers such as "1,2" (default: none, the released code)
  STRICT    1: the exit code also asks for the scores of the paper
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate import evaluate, shift_frames
from patching import REPO, select, working_copy

TOLERANCE = 3.0
METRICS = ("MOTA", "IDF1", "HOTA")
BOXES = {"CloseUp1": 2583, "CloseUp2": 3581, "Overview1": 1040, "Overview2": 721}  # Table I
LENGTHS = {"CloseUp1": 300, "CloseUp2": 300, "Overview1": 100, "Overview2": 100}
# Tables II and III of arXiv 2309.13393v2: MOTA, IDF1, HOTA.
PAPER = {
    ("optical_flow", "affine"): {
        "CloseUp1": (65.93, 72.00, 48.71), "CloseUp2": (66.13, 73.00, 56.08),
        "Overview1": (62.21, 73.72, 52.74), "Overview2": (45.08, 56.88, 41.33)},
    ("orb", "affine"): {
        "CloseUp1": (66.59, 72.83, 52.55), "CloseUp2": (66.32, 73.10, 56.12),
        "Overview1": (62.20, 74.05, 53.14), "Overview2": (41.75, 54.53, 38.75)},
    ("optical_flow", "homography"): {
        "CloseUp1": (64.85, 71.53, 51.90), "CloseUp2": (64.59, 74.99, 57.24),
        "Overview1": (60.19, 70.55, 49.85), "Overview2": (45.08, 54.66, 40.27)},
    ("orb", "homography"): {
        "CloseUp1": (67.28, 76.32, 53.80), "CloseUp2": (65.48, 74.64, 56.64),
        "Overview1": (60.48, 71.03, 51.54), "Overview2": (39.39, 57.12, 40.39)},
    ("sort", "-"): {
        "CloseUp1": (48.238, 44.27, 31.43), "CloseUp2": (47.11, 55.41, 43.48),
        "Overview1": (62.69, 73.91, 51.20), "Overview2": (49.515, 61.96, 44.431)},
}
TIMES = re.compile(r"Correction \(([\d.]+) ms\).*Tracking \d+ \(([\d.]+) ms\)")


def track(variant, sequence, data, out, code_folder):
    """Run one tracker on one sequence; return the result file."""
    images = str(data / "Dataset" / sequence / "Images") + "/"
    weights = str(data / "best.pt")
    result = out / f"{sequence}_{variant[0]}_{variant[1]}.txt"
    log = result.with_suffix(".log")
    if variant[0] == "sort":
        command = [sys.executable, str(REPO / "docker/sort_baseline.py"), images, weights, str(result)]
    else:
        # -v is declared with type=bool: only the empty string switches the window off.
        command = [sys.executable, "agriSORT.py", "-v", "", "-s", images, "-w", weights,
                   "--features", variant[0], "--transform", variant[1]]
    runs = code_folder / "runs"
    before = set(runs.iterdir()) if runs.exists() else set()
    with open(log, "w") as stream:
        code = subprocess.run(command, cwd=code_folder, stdout=stream, stderr=subprocess.STDOUT,
                              timeout=3000, check=False).returncode
    if code != 0:
        print(log.read_text()[-2000:])
        raise SystemExit(f"[demo] RESULT: FAIL ({sequence}: exit code {code})")
    if variant[0] != "sort":
        (folder,) = set(runs.iterdir()) - before
        shutil.copy(folder / "agriSORT.txt", result)
        times = [float(a) + float(b) for a, b in TIMES.findall(log.read_text())]
        if len(times) != LENGTHS[sequence] - 1:
            raise SystemExit(f"[demo] RESULT: FAIL ({sequence}: {len(times)} frames)")
        print(f"  {sequence}: {len(times) + 1} frames, camera motion + tracking "
              f"{statistics.mean(times):.1f} ms/frame", flush=True)
    return result


def show(title, scores, paper):
    """Print one table; return the differences from the paper."""
    differences = []
    print(f"  {title}")
    for sequence, score in scores.items():
        cells = []
        for metric, reference in zip(METRICS, paper[sequence]):
            differences.append(abs(score[metric] - reference))
            cells.append(f"{metric} {score[metric]:6.2f} (paper {reference:5.2f})")
        rest = " ".join(f"{k}={score[k]}" for k in
                        ("FP", "FN", "IDs", "IDFP", "IDFN", "MT", "ML"))
        print(f"    {sequence:10}" + "  ".join(cells) + "  " + rest)
    met = sum(d <= TOLERANCE for d in differences)
    print(f"    within {TOLERANCE} points: {met} of {len(differences)}, "
          f"largest difference {max(differences):.2f}", flush=True)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sort", action="store_true", help="also the official SORT")
    parser.add_argument("--all", action="store_true", help="also Table III and SORT")
    options = parser.parse_args()
    data = Path(os.environ.get("DATA_DIR", "/data"))
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="agrisort_"))
    if not (data / "best.pt").exists():
        raise SystemExit("[demo] RESULT: FAIL (no data: run docker/fetch_data.py first)")
    variants = [v for v in PAPER if options.all or v == ("optical_flow", "affine")
                or (options.sort and v[0] == "sort")]
    patches = select(os.environ.get("PATCHES", ""))
    print(f"[demo] code: {'patches ' + ', '.join(patches) if patches else 'as released'}", flush=True)
    all_scores, differences = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        code_folder = working_copy(Path(tmp) / "code", patches) if patches else REPO
        for variant in variants:
            print(f"[demo] {variant[0]} + {variant[1]}", flush=True)
            results = {s: track(variant, s, data, out, code_folder) for s in LENGTHS}
            scores = evaluate(data / "Dataset", results, LENGTHS)
            all_scores[variant] = scores
            differences[variant] = show("output file as written", scores, PAPER[variant])
            if variant[0] != "sort" and "2" not in patches:
                moved = {}
                for sequence, path in results.items():
                    moved[sequence] = path.with_suffix(".aligned")
                    shift_frames(path, moved[sequence], 1)
                show("frame numbers + 1 (image i is written as frame i-1)",
                     evaluate(data / "Dataset", moved, LENGTHS), PAPER[variant])

    ours = all_scores[("optical_flow", "affine")]
    main_differences = differences[("optical_flow", "affine")]
    working = {
        "the tracker ran on all 800 images": True,  # track() stops otherwise
        "ground truth: number of boxes of Table I": all(ours[s]["GT"] == BOXES[s] for s in BOXES),
    }
    if ("sort", "-") in all_scores:
        sort = all_scores[("sort", "-")]
        working["better than SORT on both CloseUp sequences (MOTA, IDF1, HOTA)"] = all(
            ours[s][m] > sort[s][m] for s in ("CloseUp1", "CloseUp2") for m in METRICS)
    for text, passed in working.items():
        print(f"[demo] {'PASS' if passed else 'FAIL'} {text}")
    agrees = max(main_differences) <= TOLERANCE
    print(f"[demo] {'PASS' if agrees else 'FAIL'} Table II, AgriSORT, 4 sequences: largest "
          f"difference {max(main_differences):.2f} points, limit {TOLERANCE} "
          f"({sum(d <= TOLERANCE for d in main_differences)} of 12 numbers within the limit)")
    success = all(working.values()) and (agrees or os.environ.get("STRICT") != "1")
    print(f"[demo] working parts: {'OK' if all(working.values()) else 'FAIL'}; scores of the paper: "
          f"{'reproduced' if agrees else 'NOT reproduced'}; exit code {int(not success)}")
    return int(not success)


if __name__ == "__main__":
    sys.exit(main())
