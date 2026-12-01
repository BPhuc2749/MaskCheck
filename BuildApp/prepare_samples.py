"""Recreate the local demonstration fixtures from two Test VN photos."""

import math
import shutil

import cv2
import numpy as np

from pipeline import ROOT


def main():
    data = ROOT.parent / "MaskCheck_Augmented/images/test_VN"
    first = data / "813_png.rf.c8d26d90cc15d67b0a6cddd9b5cfb6af.jpg"
    second = data / "645_png.rf.f17c77a8c09613df8322ea5945432125.jpg"
    samples = ROOT / "samples"
    samples.mkdir(exist_ok=True)
    shutil.copyfile(first, samples / "anh-mau.jpg")
    pictures = [cv2.resize(cv2.imread(str(path)), (440, 440)) for path in (first, second)]
    fps = 24
    writer = cv2.VideoWriter(str(samples / "video-mau.webm"), cv2.VideoWriter_fourcc(*"VP80"), fps, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("OpenCV không có bộ mã hóa WebM/VP8.")
    try:
        for frame_index in range(7 * fps):
            frame = np.full((480, 640, 3), (32, 25, 19), dtype=np.uint8)
            if frame_index < 3 * fps or frame_index >= 4 * fps:
                scene = 0 if frame_index < 3 * fps else 1
                x = 100 + round(19 * math.sin(frame_index / (fps * 1.45)))
                y = 20 + round(8 * math.sin(frame_index / (fps * 1.1)))
                frame[y:y+440, x:x+440] = pictures[scene]
            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    main()
