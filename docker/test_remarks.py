"""Small tests of the association, with the released code and with each patch."""
import contextlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

STILL = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def box(x, y, size=100):
    return np.array([x, y, x + size, y + size, 0.9, 0], dtype=np.float32)


def tracks_at(tracker_module, *boxes):
    tracker = tracker_module.Tracker()
    for b in boxes:
        tracker.add_track(1, tracker_module.bbox_to_meas(b), 0.05, 0.00625)
    return tracker


def detection_index(module):
    """Two new detections come before the one that belongs to the track."""
    tracker = tracks_at(module, box(100, 100))
    _, found, _, _ = tracker.associate_tracks([box(1000, 0), box(1500, 0), box(100, 100)])
    return list(found) == [2], f"track matched with detection {[int(i) for i in found]}, expected [2]"


def iou_limit(module):
    """The second detection overlaps only the first track, which has a better one."""
    tracker = tracks_at(module, box(100, 100), box(1000, 100))
    detections = [box(100, 100), box(140, 100)]
    tracks, found, _, _ = tracker.associate_tracks(detections)
    values = [module.compute_iou([tracker.tracks[t]], [detections[d]])[0, 0] for t, d in zip(tracks, found)]
    return min(values) >= 0.3, f"IoU of the matched pairs {[round(float(v), 2) for v in values]}, limit 0.3"


def track_position(module):
    """Track 0 is deleted; then track 1 has no detections and track 2 has."""
    tracker = tracks_at(module, box(100, 100), box(500, 100), box(1000, 100))
    tracker.remove_track(tracker.tracks[0])
    frames = 0
    for _ in range(60):
        with contextlib.redirect_stdout(io.StringIO()):
            tracker.update_tracks([box(1000, 100)], STILL, None)
        frames += any(track.id == 1 for track in tracker.tracks)
    return frames < 10, f"track without detections kept for {frames} of 60 frames, expected 9"


TESTS = (detection_index, iou_limit, track_position)


def main():
    if len(sys.argv) > 1:
        sys.path.insert(0, sys.argv[1])
        from tracker import tracker as module
        for test in TESTS:
            passed, text = test(module)
            print(f"  {test.__name__:16} {'ok   ' if passed else 'WRONG'} {text}")
        return
    from patching import working_copy
    with tempfile.TemporaryDirectory() as tmp:
        for numbers in ([], ["3"], ["4"], ["5"], ["3", "4", "5"]):
            print(f"[test] patches: {', '.join(numbers) or 'none (released code)'}", flush=True)
            tree = working_copy(Path(tmp) / ("t" + "".join(numbers)), numbers)
            subprocess.run([sys.executable, __file__, str(tree)], check=True)


if __name__ == "__main__":
    main()
