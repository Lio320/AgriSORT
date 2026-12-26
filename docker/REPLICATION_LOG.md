---
venue: ICRA
year: 2024
repo: Lio320__AgriSORT
url: https://github.com/Lio320/AgriSORT
commit: aff5b8f
paper: "AgriSORT: A Simple Online Real-time Tracking-by-Detection framework for robotics in precision agriculture"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/ (fetch_data.py, run_demo.py, evaluate.py, sort_baseline.py, patching.py, try_patches.py, stored_detector.py, test_remarks.py, patches)
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: "downloaded: the authors' YOLOv5s weights (15 MB) and complete dataset with ground truth (4 sequences, 800 images, 1.6 GB), public Google Drive"
demo: "unmodified agriSORT.py with the authors' weights on the 4 sequences of the paper, scored with TrackEval against Table II"
run_command: "python3 docker/fetch_data.py data && docker build -t agrisort:demo . && docker run --rm -v $PWD/data:/data:ro agrisort:demo"
result: partial
result_detail: "The tracker runs on all the authors' data, but Table II is not reproduced (the first version of the demo printed FAIL): MOTA 57.0 / 53.5 / -31.1 / -93.6 (paper 65.9 / 66.1 / 62.2 / 45.1), HOTA 45.7 / 52.2 / 34.2 / 24.0 (paper 48.7 / 56.1 / 52.7 / 41.3); better than SORT on the 2 CloseUp sequences, much worse on the 2 Overview ones. In a side test with five code errors corrected, HOTA is within 0.8 points of the paper on all 4 (48.2 / 55.3 / 52.4 / 40.8), MOTA is not."
fixes: "window switched off with -v '' (type=bool); image folder given explicitly (the default path fails with the published dataset); YOLOv5 at the commit in the authors' history, with ultralytics 8.0.109 of the same week; numpy 1.23.5 and other unversioned packages pinned; evaluation added (TrackEval)"
image_size: 4.85GB
build_minutes: 41
work_minutes: 90
date: "2026-12-25"
---

## Summary

AgriSORT tracks bunches of table grapes in video from a moving camera. A YOLOv5s detector finds the bunches, sparse optical flow gives the camera motion, and a Kalman filter with IoU matching keeps the identities.

The authors publish the weights and the complete dataset with ground truth, so the paper's main experiment could be run in full. The code runs without changes. Its results do not match Table II: none of the 12 numbers is within the 3 points allowed. The two CloseUp sequences are 3 to 13 points low. On the two Overview sequences MOTA is negative, because hidden tracks are written to the result file and count as false positives.

The official SORT with the same detections comes close to the paper's SORT rows (8 of 12 numbers within 3 points). This suggests that the detector, the data and the evaluation are sound, and that the difference is in AgriSORT's own output or in how the authors scored it.

The causes are visible in the code: it writes unconfirmed and lost tracks to the result file, numbers the frames one too low, and has three errors in the association of tracks and detections. With all five corrected in a side test, HOTA is within 0.8 points of the paper on all four sequences. This suggests that the authors' results came from a different version of the code or of the output. MOTA still differs by 6 to 30 points, and IDF1 by 3 to 9.

## Repository

- `agriSORT.py`: entry point. Loads YOLOv5 from a separate clone in `./yolov5` and writes `runs/trackN/agriSORT.txt` in MOT format.
- `tracker/tracker.py`: camera motion, association, track life cycle. `tracker/kalmanFilter.py`: prediction and update.
- `tools/`: image and video loader, OpenCV window, two rosbag converters (ROS 1, not used).
- No evaluation script, no compared trackers, no training code, no Docker files, no licence file.
- Issue #3 (2024) also reports lower scores with TrackEval than in the paper. The author answers that the code is the final version, and that small variations can come from the detections, the Kalman parameters and the TrackEval version and settings. Issue #4 confirms the standard TrackEval.
- Branches: `SaveCrops` (saves crops) and `yolo11` (another detector, other default options) do not change the points described below. `yolo11` corrects the predicted y coordinate (see the notes at the end).

## Steps

1. **Data.** Both Drive folders are public. The README's download command for the dataset repeats the folder of the weights by mistake; the link above it is correct. The number of boxes and tracks in the ground truth equals Table I for all four sequences. CloseUp1 is 1920x1080, not 1280x720 as in Table I.
2. **YOLOv5 version.** The README pins none. The repository's history contains a link to YOLOv5 `c3c1304` (commit b8fbcc5, 2023-05-26), so this one is used.
3. **Pass criterion, written before the first run:** default options, result file as written by the code, TrackEval; MOTA, IDF1 and HOTA of the four AgriSORT rows of Table II all within 3.0 points. It was not changed.
4. **First run failed:** `ModuleNotFoundError: No module named 'ultralytics.yolo'`. The image had ultralytics 8.1.9, from an earlier `requirements.txt` of the authors; YOLOv5 `c3c1304` needs a release of its own time. Fixed with 8.0.109 (2023-05-25).
5. **Runs.** The default configuration ran twice on the GPU (byte-identical files) and once on the CPU (same scores): FAIL each time. The variants of Table III and SORT ran once on the GPU.
6. **README commands in the container.** `python3 agriSORT.py` stops because it opens a window. `-v False` does the same: the option has `type=bool`, so only `-v ""` switches it off. With the window off, the default source `Dataset/CloseUp1/` fails (`!_src.empty()`), because the images are in `Dataset/CloseUp1/Images/`. `--features ORB`, as the help text writes it, fails with `UnboundLocalError`; `orb` works.
7. **Diagnosis after the FAIL**, with the authors' `Tracker` class and stored detections. See below.

## Result

Default configuration (optical flow + affine), result file as written, against Table II:

| Sequence | MOTA (paper) | IDF1 (paper) | HOTA (paper) | IDFP (paper "FP") | IDFN (paper "FN") | IDs (paper) |
| --- | --- | --- | --- | --- | --- | --- |
| CloseUp1 | 56.99 (65.93) | 62.10 (72.00) | 45.71 (48.71) | 866 (459) | 1030 (872) | 19 (11) |
| CloseUp2 | 53.53 (66.13) | 65.13 (73.00) | 52.20 (56.08) | 1358 (655) | 1196 (1146) | 20 (10) |
| Overview1 | -31.06 (62.21) | 44.57 (73.72) | 34.22 (52.74) | 1070 (255) | 435 (284) | 16 (12) |
| Overview2 | -93.62 (45.08) | 29.83 (56.88) | 24.02 (41.33) | 1224 (298) | 380 (316) | 26 (14) |

The FP and FN columns of the paper are the identity counts of TrackEval (IDFP, IDFN) in the AgriSORT rows; see "In the paper" below. The counts that enter MOTA (CLEAR) are, in our run, FP 464 / 903 / 991 / 1107 and FN 628 / 741 / 356 / 263.

```
[demo] RESULT: FAIL (Table II, AgriSORT, 4 sequences: largest difference 138.70 points, limit 3.0)
```

Official SORT (default parameters) with the same detections, against the SORT rows of Table II:

| Sequence | MOTA (paper) | IDF1 (paper) | HOTA (paper) |
| --- | --- | --- | --- |
| CloseUp1 | 50.75 (48.24) | 46.65 (44.27) | 35.04 (31.43) |
| CloseUp2 | 48.59 (47.11) | 57.27 (55.41) | 46.37 (43.48) |
| Overview1 | 60.58 (62.69) | 70.90 (73.91) | 52.11 (51.20) |
| Overview2 | 41.33 (49.52) | 55.33 (61.96) | 43.96 (44.43) |

AgriSORT is better than SORT on both CloseUp sequences in all three metrics, as in the paper. On the Overview sequences it is much worse, while the paper reports similar values.

Variants of Table III, MOTA / HOTA, result file as written (paper):

| Sequence | ORB + affine | LK + homography | ORB + homography |
| --- | --- | --- | --- |
| CloseUp1 | 57.0 / 45.3 (66.6 / 52.6) | 54.8 / 44.5 (64.9 / 51.9) | 55.2 / 43.9 (67.3 / 53.8) |
| CloseUp2 | 53.8 / 52.2 (66.3 / 56.1) | 56.0 / 52.1 (64.6 / 57.2) | 53.7 / 52.1 (65.5 / 56.6) |
| Overview1 | -37.1 / 33.4 (62.2 / 53.1) | -32.4 / 33.5 (60.2 / 49.9) | -41.9 / 32.1 (60.5 / 51.5) |
| Overview2 | -99.5 / 23.8 (41.8 / 38.8) | -93.3 / 24.8 (45.1 / 40.3) | -104.2 / 24.4 (39.4 / 40.4) |

As in the paper, the four variants give similar scores, and ORB is slower than optical flow (80-103 against 33-67 ms per frame for camera motion and tracking, in the same run on a shared machine). The absolute times are not comparable with the paper's.

### Why the numbers differ

**In the code:**

- **Unconfirmed and lost tracks are written to the file.** `agriSORT.py` draws only tracks with `display` set, but writes all of them. A track is meant to be deleted 10 frames after its last detection, but the third association error below can keep it for ever.
- **Frame numbers are one too low.** Image `i` is written as frame `i-1`, while images and ground truth both start at 1. This was `i` until commit 4c92b91.
- **Association errors**, confirmed with small tests. When two or more detections are unmatched, a track can be updated with the wrong detection. Pairs with an overlap below the 0.3 limit can still be matched. Track identifiers are compared with list positions (`tracker.py` line 178), which stop being equal once a track has been deleted. Matched tracks can then be counted as unmatched, and tracks without a detection may never age: in a small test, one was kept for all 60 frames instead of 9.

**In the ground truth:** in the Overview images checked, many of the "false positives" are real bunches in the background that are not labelled.

**Side test** (not part of the criterion): only displayed tracks, frame numbers corrected, two detector thresholds. FP and FN are the CLEAR counts, so they cannot be compared with the columns of the paper.

| Sequence | conf 0.3: MOTA / HOTA, FP / FN / IDs | conf 0.5: MOTA / HOTA, FP / FN / IDs | Paper: MOTA / HOTA |
| --- | --- | --- | --- |
| CloseUp1 | 59.6 / 46.2, 246 / 784 / 13 | 52.5 / 40.5, 144 / 1069 / 14 | 65.9 / 48.7 |
| CloseUp2 | 55.7 / 53.3, 510 / 1064 / 13 | 53.6 / 45.0, 290 / 1348 / 25 | 66.1 / 56.1 |
| Overview1 | 43.6 / 48.4, 330 / 249 / 8 | 47.1 / 48.8, 251 / 287 / 12 | 62.2 / 52.7 |
| Overview2 | 11.7 / 37.1, 383 / 242 / 12 | 23.4 / 40.3, 250 / 290 / 12 | 45.1 / 41.3 |

None of the 20 settings tried (thresholds 0.3 to 0.7, all or displayed tracks, both frame numberings) reaches the paper's MOTA on any sequence. The settings the authors used are not known.

**Second side test** (not part of the criterion): threshold 0.3, stored detections, and the three association errors corrected in memory as well.

| Sequence | MOTA (paper) | IDF1 (paper) | HOTA (paper) | FP / FN / IDs |
| --- | --- | --- | --- | --- |
| CloseUp1 | 60.1 (65.9) | 63.1 (72.0) | 48.2 (48.7) | 216 / 800 / 14 |
| CloseUp2 | 59.8 (66.1) | 68.6 (73.0) | 55.3 (56.1) | 387 / 1042 / 12 |
| Overview1 | 49.6 (62.2) | 71.0 (73.7) | 52.4 (52.7) | 270 / 250 / 4 |
| Overview2 | 14.7 (45.1) | 51.8 (56.9) | 40.8 (41.3) | 367 / 240 / 8 |

HOTA now agrees with the paper on all four sequences (largest difference 0.8), and is better than SORT's on three of the four. Most of the change on the Overview sequences comes from leaving out the hidden tracks. With the association corrected but every track still written, MOTA there stays negative (-25.9 and -87.4 with the published frame numbers).

**In the paper:** MOTA is 1 - (FP + FN + IDs) / boxes, with the CLEAR counts. An earlier version of this log said that the MOTA of the AgriSORT rows does not follow from the FP and FN columns. That was a wrong reading. With the boxes of Table I and TP = boxes - FN, 2TP / (2TP + FP + FN) gives 72.00, 73.00, 73.72 and 56.88, which are exactly the IDF1 values of the four AgriSORT rows. The two columns are therefore the identity counts (IDFP, IDFN), which TrackEval also prints, and there is no contradiction with MOTA. The same holds for most rows of the other trackers; in CloseUp1, ByteTrack, OC-SORT, SORT and StrongSORT have the CLEAR counts.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Lio320__AgriSORT.git
cd Lio320__AgriSORT
python3 docker/fetch_data.py <data>        # 1.6 GB, can be restarted
docker build -t osrr/lio320__agrisort:demo .
docker run --rm --gpus all -v <data>:/data:ro osrr/lio320__agrisort:demo
```

This is the setup of the first replication, whose demo ends with the FAIL line above and exit code 1. It takes about 2 minutes on a laptop GPU, or 12 minutes on 2 CPU cores with the same scores. The commands for the present branch are in the header of the `Dockerfile`; its demo prints the same criterion with the same limit, but the exit code only tells if the working parts work (`-e STRICT=1` also asks for the scores of the paper).

## Limitations / notes

- The MOTA, IDF1, FP, FN and ID values of the default runs were computed again with separate code: all identical on the four sequences.
- The detector was not trained or changed; only the released weights were used.
- TrackEval (12c8791) and SORT (2236dff) are third-party tools fetched during the image build. The paper used TrackEval too; its settings are not published. SORT's settings in the paper are not stated.
- BoT-SORT, ByteTrack, OC-SORT and StrongSORT were not run: the repository does not include them or their settings.
- The Kalman noise is not multiplied by the frame time as in Eq. 5 of the paper, and the predicted y coordinate uses the already updated x, unlike Eq. 4 (corrected in the branch `yolo11`). The effect of these two differences was not measured.
- The detector threshold (0.3) and image size (1280) are the code's defaults; the paper does not state them.
- The unversioned `requirements.txt` was not installed as it is.
- The build took 41 minutes because of a slow network; a rebuild from the Python packages on took 1 minute.

## Test of this branch

The branch was tested on a second computer (2 CPU cores, no GPU) with a new download of the data, at the same upstream commit (aff5b8f). The Docker files were extended with the options `PATCHES` and `STRICT`, the patches and their tests, and the identity counts in the tables. The criterion and its limit are the same as before the first run.

### Demo

The released code (`python docker/run_demo.py --sort`, 24 minutes in all, about half of it for SORT). All scores are the same as in the first replication:

```
[demo] code: as released
[demo] optical_flow + affine
  CloseUp1: 300 frames, camera motion + tracking 82.5 ms/frame
  CloseUp2: 300 frames, camera motion + tracking 49.7 ms/frame
  Overview1: 100 frames, camera motion + tracking 53.9 ms/frame
  Overview2: 100 frames, camera motion + tracking 55.6 ms/frame
  output file as written
    CloseUp1  MOTA  56.99 (paper 65.93)  IDF1  62.10 (paper 72.00)  HOTA  45.71 (paper 48.71)  FP=464 FN=628 IDs=19 IDFP=866 IDFN=1030 MT=11 ML=3
    CloseUp2  MOTA  53.53 (paper 66.13)  IDF1  65.13 (paper 73.00)  HOTA  52.20 (paper 56.08)  FP=903 FN=741 IDs=20 IDFP=1358 IDFN=1196 MT=12 ML=1
    Overview1 MOTA -31.06 (paper 62.21)  IDF1  44.57 (paper 73.72)  HOTA  34.22 (paper 52.74)  FP=991 FN=356 IDs=16 IDFP=1070 IDFN=435 MT=5 ML=0
    Overview2 MOTA -93.62 (paper 45.08)  IDF1  29.83 (paper 56.88)  HOTA  24.02 (paper 41.33)  FP=1107 FN=263 IDs=26 IDFP=1224 IDFN=380 MT=10 ML=2
    within 3.0 points: 0 of 12, largest difference 138.70
  frame numbers + 1 (image i is written as frame i-1)
    CloseUp1  MOTA  58.81 (paper 65.93)  IDF1  63.09 (paper 72.00)  HOTA  46.73 (paper 48.71)  FP=442 FN=606 IDs=16 IDFP=841 IDFN=1005 MT=11 ML=3
    CloseUp2  MOTA  54.06 (paper 66.13)  IDF1  65.46 (paper 73.00)  HOTA  53.15 (paper 56.08)  FP=893 FN=731 IDs=21 IDFP=1346 IDFN=1184 MT=14 ML=1
    Overview1 MOTA   0.87 (paper 62.21)  IDF1  55.10 (paper 73.72)  HOTA  42.82 (paper 52.74)  FP=826 FN=191 IDs=14 IDFP=927 IDFN=292 MT=13 ML=0
    Overview2 MOTA -68.10 (paper 45.08)  IDF1  36.05 (paper 56.88)  HOTA  30.44 (paper 41.33)  FP=1018 FN=174 IDs=20 IDFP=1153 IDFN=309 MT=17 ML=4
    within 3.0 points: 2 of 12, largest difference 113.18
[demo] sort + -
  output file as written
    CloseUp1  MOTA  50.75 (paper 48.24)  IDF1  46.65 (paper 44.27)  HOTA  35.04 (paper 31.43)  FP=71 FN=1173 IDs=28 IDFP=533 IDFN=1635 MT=4 ML=6
    CloseUp2  MOTA  48.59 (paper 47.11)  IDF1  57.27 (paper 55.41)  HOTA  46.37 (paper 43.48)  FP=187 FN=1618 IDs=36 IDFP=509 IDFN=1940 MT=7 ML=5
    Overview1 MOTA  60.58 (paper 62.69)  IDF1  70.90 (paper 73.91)  HOTA  52.11 (paper 51.20)  FP=89 FN=310 IDs=11 IDFP=160 IDFN=381 MT=7 ML=2
    Overview2 MOTA  41.33 (paper 49.52)  IDF1  55.33 (paper 61.96)  HOTA  43.96 (paper 44.43)  FP=113 FN=297 IDs=13 IDFP=189 IDFN=373 MT=11 ML=9
    within 3.0 points: 8 of 12, largest difference 8.18
[demo] PASS the tracker ran on all 800 images
[demo] PASS ground truth: number of boxes of Table I
[demo] PASS better than SORT on both CloseUp sequences (MOTA, IDF1, HOTA)
[demo] FAIL Table II, AgriSORT, 4 sequences: largest difference 138.70 points, limit 3.0 (0 of 12 numbers within the limit)
[demo] working parts: OK; scores of the paper: NOT reproduced; exit code 0
```

With the five patches (`-e PATCHES=all`, 11 minutes):

```
[demo] code: patches 1, 2, 3, 4, 5
[demo] optical_flow + affine
  CloseUp1: 300 frames, camera motion + tracking 70.2 ms/frame
  CloseUp2: 300 frames, camera motion + tracking 45.2 ms/frame
  Overview1: 100 frames, camera motion + tracking 50.5 ms/frame
  Overview2: 100 frames, camera motion + tracking 48.8 ms/frame
  output file as written
    CloseUp1  MOTA  59.97 (paper 65.93)  IDF1  62.95 (paper 72.00)  HOTA  48.20 (paper 48.71)  FP=216 FN=804 IDs=14 IDFP=554 IDFN=1142 MT=9 ML=4
    CloseUp2  MOTA  59.76 (paper 66.13)  IDF1  68.57 (paper 73.00)  HOTA  55.34 (paper 56.08)  FP=387 FN=1042 IDs=12 IDFP=695 IDFN=1350 MT=11 ML=1
    Overview1 MOTA  49.62 (paper 62.21)  IDF1  71.05 (paper 73.72)  HOTA  52.44 (paper 52.74)  FP=270 FN=250 IDs=4 IDFP=314 IDFN=294 MT=9 ML=0
    Overview2 MOTA  14.70 (paper 45.08)  IDF1  51.75 (paper 56.88)  HOTA  40.79 (paper 41.33)  FP=367 FN=240 IDs=8 IDFP=442 IDFN=315 MT=12 ML=5
    within 3.0 points: 5 of 12, largest difference 30.38
[demo] PASS the tracker ran on all 800 images
[demo] PASS ground truth: number of boxes of Table I
[demo] FAIL Table II, AgriSORT, 4 sequences: largest difference 30.38 points, limit 3.0 (5 of 12 numbers within the limit)
[demo] working parts: OK; scores of the paper: NOT reproduced; exit code 0
```

The result files of both runs are byte-identical to those made with stored detections below.

### Each correction alone and together

`docker/try_patches.py`, confidence 0.3. The detector runs once for each sequence, and `agriSORT.py` then takes the stored detections. Each cell has MOTA / IDF1 / HOTA; the patches are in `docker/patches`.

| Patches | CloseUp1 | CloseUp2 | Overview1 | Overview2 |
| --- | --- | --- | --- | --- |
| Released code | 57.0 / 62.1 / 45.7 | 53.5 / 65.1 / 52.2 | -31.1 / 44.6 / 34.2 | -93.6 / 29.8 / 24.0 |
| 1: only displayed tracks | 58.5 / 63.0 / 45.2 | 55.6 / 67.7 / 52.2 | 14.4 / 52.6 / 38.9 | -8.7 / 39.5 / 29.4 |
| 2: frame number | 58.8 / 63.1 / 46.7 | 54.1 / 65.5 / 53.1 | 0.9 / 55.1 / 42.8 | -68.1 / 36.0 / 30.4 |
| 3: detection index | 57.0 / 62.1 / 45.7 | 52.1 / 63.7 / 51.4 | -28.3 / 46.0 / 35.5 | -87.0 / 32.6 / 26.1 |
| 4: IoU limit | 54.7 / 66.0 / 49.8 | 53.2 / 65.0 / 52.3 | -30.3 / 47.3 / 36.1 | -96.4 / 30.8 / 25.0 |
| 5: track position | 57.5 / 60.9 / 46.0 | 56.9 / 64.2 / 53.1 | -26.9 / 45.3 / 34.9 | -92.4 / 29.5 / 24.1 |
| 1 and 2 | 59.6 / 64.0 / 46.2 | 55.7 / 67.7 / 53.3 | 43.6 / 64.8 / 48.4 | 11.7 / 48.0 / 37.1 |
| 3, 4 and 5 | 57.6 / 61.2 / 48.0 | 57.9 / 65.8 / 54.2 | -25.9 / 48.9 / 37.5 | -87.4 / 32.7 / 27.1 |
| All five | 60.0 / 63.0 / 48.2 | 59.8 / 68.6 / 55.3 | 49.6 / 71.0 / 52.4 | 14.7 / 51.8 / 40.8 |
| Paper | 65.9 / 72.0 / 48.7 | 66.1 / 73.0 / 56.1 | 62.2 / 73.7 / 52.7 | 45.1 / 56.9 / 41.3 |

The table confirms the side tests above. The small difference in CloseUp1 (MOTA 59.97 here, 60.1 above) probably comes from two separate implementations of the corrections. Alone, patches 3 and 4 make some values slightly worse; they help together with patch 5.

Largest differences from the paper with all five: MOTA 30.4, IDF1 9.1 and HOTA 0.7 points.

### Other detector thresholds

`docker/try_patches.py --settings`: thresholds 0.1 to 0.7, with the released code, with patches 1 and 2, and with all five (21 settings). None reaches the MOTA of the paper on any sequence. The nearest values are 62.2 / 59.8 / 54.4 / 27.6 (paper 65.9 / 66.1 / 62.2 / 45.1), each with a different setting. With all five patches, HOTA on the Overview sequences hardly depends on the threshold between 0.2 and 0.6 (51.8 to 52.4 and 40.1 to 41.3). On CloseUp1, HOTA at 0.1 is 53.1, higher than in the paper.

### Small tests of the association

`docker/test_remarks.py` uses the authors' `Tracker` with a few invented boxes:

```
[test] patches: none (released code)
  detection_index  WRONG track matched with detection [1], expected [2]
  iou_limit        WRONG IoU of the matched pairs [1.0, 0.0], limit 0.3
  track_position   WRONG track without detections kept for 60 of 60 frames, expected 9
[test] patches: 3
  detection_index  ok    track matched with detection [2], expected [2]
  iou_limit        WRONG IoU of the matched pairs [1.0, 0.0], limit 0.3
  track_position   WRONG track without detections kept for 60 of 60 frames, expected 9
[test] patches: 4
  detection_index  WRONG track matched with detection [1], expected [2]
  iou_limit        ok    IoU of the matched pairs [1.0], limit 0.3
  track_position   WRONG track without detections kept for 60 of 60 frames, expected 9
[test] patches: 5
  detection_index  WRONG track matched with detection [1], expected [2]
  iou_limit        WRONG IoU of the matched pairs [1.0, 0.0], limit 0.3
  track_position   ok    track without detections kept for 9 of 60 frames, expected 9
[test] patches: 3, 4, 5
  detection_index  ok    track matched with detection [2], expected [2]
  iou_limit        ok    IoU of the matched pairs [1.0], limit 0.3
  track_position   ok    track without detections kept for 9 of 60 frames, expected 9
```

### Frame numbers

The images and the ground truth both have the frames 1 to 300 (1 to 100 in the Overview sequences). The raw detections of image `i` were compared with the labels of frame `i + k`. In all four sequences the mean overlap is largest for `k = 0` (Overview1: 81.5 % of the labels found with `k = 0`, 62.5 % with `k = -1`). So the labels do not have the offset of the result file.
