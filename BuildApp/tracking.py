"""Match faces across frames and aggregate mask observations."""

from collections import Counter
from dataclasses import dataclass

WITH_MASK = "with_mask"
WITHOUT_MASK = "without_mask"


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    label: str
    confidence: float


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


@dataclass
class Track:
    box: tuple
    label: str
    last_frame: int
    observation: int
    pending: int = 0

    def observe(self, detection, frame, observation):
        if detection.label == self.label:
            self.pending = 0
        else:
            self.pending = self.pending + 1 if observation == self.observation + 1 else 1
            if self.pending >= 3:
                self.label = detection.label
                self.pending = 0
        self.box = detection.box
        self.last_frame = frame
        self.observation = observation


class Tracker:
    def __init__(self, fps):
        self.max_gap = max(1, round(0.5 * fps))
        self.tracks = {}
        self.next_id = 1

    def move(self, visible):
        for key, _, detection in visible:
            self.tracks[key].box = detection.box

    def update(self, detections, frame, observation=None):
        observation = frame if observation is None else observation
        self.tracks = {
            key: track for key, track in self.tracks.items()
            if frame - track.last_frame <= self.max_gap + 1
        }
        candidates = []
        for key, track in self.tracks.items():
            for index, detection in enumerate(detections):
                overlap = iou(track.box, detection.box)
                if overlap >= 0.30:
                    candidates.append((-overlap, key, index))

        matched = {}
        used = set()
        for _, key, index in sorted(candidates):
            if key not in used and index not in matched:
                self.tracks[key].observe(detections[index], frame, observation)
                matched[index] = key
                used.add(key)

        visible = []
        for index, detection in enumerate(detections):
            key = matched.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(detection.box, detection.label, frame, observation)
            visible.append((key, self.tracks[key].label, detection))
        return visible


def summarize(counts):
    masked, unmasked = counts[WITH_MASK], counts[WITHOUT_MASK]
    total = masked + unmasked
    return {
        WITH_MASK: masked,
        WITHOUT_MASK: unmasked,
        "total": total,
        "rate": masked / total if total else None,
    }


class VideoStats:
    def __init__(self):
        self.second = 0
        self.votes = {}
        self.rows = []
        self.totals = Counter()

    def _finish_second(self):
        counts = Counter()
        for votes, last_label in self.votes.values():
            label = max(votes, key=lambda candidate: (votes[candidate], candidate == last_label))
            counts[label] += 1
        self.rows.append({"second": self.second, **summarize(counts)})
        self.totals.update(counts)
        self.votes.clear()

    def observe(self, second, visible):
        while second > self.second:
            self._finish_second()
            self.second += 1
        for key, label, _ in visible:
            votes, _ = self.votes.get(key, (Counter(), None))
            votes[label] += 1
            self.votes[key] = (votes, label)

    def finish(self):
        self._finish_second()
        return {"summary": summarize(self.totals), "seconds": self.rows}
