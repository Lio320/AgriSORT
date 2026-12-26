"""Run agriSORT.py with detections from a file, to repeat the tracking quickly.

Usage (inside a copy of the authors' code): stored_detector.py <file.npz> [agriSORT.py options]
The file is made with the real detector (confidence 0.05) the first time. Only
torch.hub.load is replaced; the tracker and the result file are the authors'.
"""
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

LOWEST = 0.05
store = Path(sys.argv[1])
load = torch.hub.load


class Detector:
    """Same interface as the YOLOv5 model, as far as agriSORT.py uses it."""

    def __init__(self, *args, **kwargs):
        self.conf = self.iou = None
        self.frame = 0
        self.saved = dict(np.load(store)) if store.exists() else None
        if self.saved is None:
            self.model = load(*args, **kwargs)
            self.new = {}

    def __call__(self, image, size):
        self.frame += 1
        key = str(self.frame)
        if self.saved is None:
            self.model.conf, self.model.iou = LOWEST, self.iou
            self.new[key] = self.model(image, size=size).xyxy[0].cpu().numpy()
            boxes = self.new[key]
        else:
            boxes = self.saved[key]
        return SimpleNamespace(xyxy=[torch.from_numpy(boxes[boxes[:, 4] > self.conf])])


detectors = []


def make(*args, **kwargs):
    detectors.append(Detector(*args, **kwargs))
    return detectors[-1]


torch.hub.load = make
sys.argv = ["agriSORT.py"] + sys.argv[2:]
sys.path[0] = str(Path.cwd())
runpy.run_path("agriSORT.py", run_name="__main__")
if detectors[0].saved is None:
    np.savez_compressed(store, **detectors[0].new)
