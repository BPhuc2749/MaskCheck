"""Assemble an explicit upload allowlist. Never copies tokens, datasets or venvs."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "deploy" / ".space-build"
EXPECTED = "6ab208a780907bf47e605cb69ad01477f8f6c75782b31edc4492e6557d876c28"


def prepare():
    BUNDLE.mkdir(exist_ok=True)
    weights = ROOT / "Train_CaiTien/yolov8s_WIoU/yolov8s_WIoU/weights/best.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Checkpoint SHA-256 differs from the reviewed MaskCheck model.")
    copies = {name: ROOT / "deploy/huggingface" / name for name in
              ["app.py", "online_engine.py", "README.md", "requirements.txt", "packages.txt"]}
    copies.update({f"engine/{name}": ROOT / "BuildApp" / name for name in
                   ["pipeline.py", "tracking.py", "motion.py", "video_encoder.py"]})
    copies["weights/best.pt"] = weights
    copies["samples/anh-mau.jpg"] = ROOT / "BuildApp/samples/anh-mau.jpg"
    for target, source in copies.items():
        destination = BUNDLE / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    # Generate a short, browser-compatible sample from the existing demo video.
    import cv2
    import imageio_ffmpeg
    import subprocess
    sample = BUNDLE / "samples/video-ngan.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(ROOT / "BuildApp/samples/video-cong-cong.mp4"), "-t", "5",
                    "-vf", "scale=640:-2,fps=15", "-c:v", "libx264", "-preset", "fast",
                    "-crf", "25", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                    str(sample)], check=True)
    files = sorted([*copies, "samples/video-ngan.mp4"])
    manifest = {name: {"bytes": (BUNDLE / name).stat().st_size,
                       "sha256": hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest()}
                for name in files}
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"bundle": str(BUNDLE), "files": files,
                      "total_bytes": sum(x["bytes"] for x in manifest.values())}, indent=2))
    return BUNDLE


if __name__ == "__main__":
    prepare()
