"""Propagate detected face boxes between model predictions."""

from dataclasses import replace

import cv2
import numpy as np


class Motion:
    def __init__(self, size):
        width, height = size
        factor = min(1.0, 480 / max(size))
        self.size = (max(1, round(width * factor)), max(1, round(height * factor)))
        self.sx, self.sy = self.size[0] / width, self.size[1] / height
        self.width, self.height = size

    def gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if (gray.shape[1], gray.shape[0]) != self.size:
            gray = cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)
        return gray

    def cut(self, previous, current):
        return cv2.mean(cv2.absdiff(previous[::4, ::4], current[::4, ::4]))[0] > 36

    def shift(self, previous, current, detections):
        if not detections:
            return []
        points = np.array([
            ((x1 + (x2 - x1) * u) * self.sx, (y1 + (y2 - y1) * v) * self.sy)
            for detection in detections
            for x1, y1, x2, y2 in [detection.box]
            for u in (.25, .5, .75) for v in (.25, .5, .75)
        ], dtype=np.float32).reshape(-1, 1, 2)
        moved, status, error = cv2.calcOpticalFlowPyrLK(
            previous, current, points, None, winSize=(15, 15), maxLevel=2
        )
        if moved is None:
            return [None] * len(detections)
        valid = status.ravel().astype(bool) & (error.ravel() < 28)
        delta = (moved - points).reshape(-1, 9, 2)
        result = []
        for detection, movement, support in zip(detections, delta, valid.reshape(-1, 9)):
            prediction = None
            x1, y1, x2, y2 = detection.box
            if np.count_nonzero(support) >= 3:
                dx, dy = np.median(movement[support], axis=0)
                dx, dy = dx / self.sx, dy / self.sy
                box = (max(0., x1 + dx), max(0., y1 + dy),
                       min(self.width - 1., x2 + dx), min(self.height - 1., y2 + dy))
                if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                    prediction = replace(detection, box=box)
            else:
                left, top = max(0, int(x1 * self.sx)), max(0, int(y1 * self.sy))
                right, bottom = round(x2 * self.sx), round(y2 * self.sy)
                if right > left and bottom > top:
                    old = previous[top:bottom, left:right]
                    new = current[top:bottom, left:right]
                    if old.size and cv2.mean(cv2.absdiff(old, new))[0] < 8:
                        prediction = detection
            result.append(prediction)
        return result
