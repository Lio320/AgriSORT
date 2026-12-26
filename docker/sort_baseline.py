"""Official SORT (abewley/sort, default parameters) with AgriSORT's detections.

Usage: sort_baseline.py <images> <weights> <output file>
The detector call is the same as in agriSORT.py.
"""
import os
import sys

import cv2
import torch

sys.path.insert(0, "/opt/sort")
from sort import Sort  # noqa: E402


def main(images, weights, output):
    model = torch.hub.load("./yolov5", "custom", path=weights, source="local")
    model.conf = 0.3
    model.iou = 0.5
    tracker = Sort()
    with open(output, "w") as out, open(output + ".det", "w") as det:
        for number, name in enumerate(sorted(os.listdir(images)), 1):
            gray = cv2.cvtColor(cv2.imread(os.path.join(images, name)), cv2.COLOR_BGR2GRAY)
            boxes = model(gray, size=1280).xyxy[0].cpu().numpy()
            for x1, y1, x2, y2, conf in boxes[:, :5]:
                det.write(f"{number},-1,{x1},{y1},{x2 - x1},{y2 - y1},{conf},-1,-1,-1\n")
            for x1, y1, x2, y2, track in tracker.update(boxes[:, :5]):
                out.write(f"{number},{int(track)},{x1},{y1},{x2 - x1},{y2 - y1},1,-1,-1,-1\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
