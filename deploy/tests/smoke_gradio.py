"""Test image and video through Gradio's public queue/API, locally or on HF."""
import argparse
from pathlib import Path

from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7861")
    args = parser.parse_args()
    client = Client(args.url, verbose=False)
    samples = ROOT / "deploy/.space-build/samples"
    result = client.predict(handle_file(str(samples / "anh-mau.jpg")), .35, api_name="/detect_image")
    print("Image summary:", result[1], flush=True)
    assert len(result[2]["data"]) == 4, result[2]
    assert Path(result[0]).read_bytes().startswith(b'\x89PNG')
    print("PASS: Gradio image queue, four detections and PNG download", flush=True)
    result = client.predict({"video": handle_file(str(samples / "video-ngan.mp4"))}, .35, api_name="/detect_video")
    print("Video summary:", result[1], flush=True)
    assert Path(result[2]).is_file() and Path(result[3]).stat().st_size > 1000
    assert 'second,with_mask,without_mask,total,rate' in Path(result[2]).read_text(encoding="utf-8-sig")
    print("PASS: Gradio video queue, WebM and CSV downloads", flush=True)


if __name__ == "__main__":
    main()
