"""Integration test against the running Docker BuildApp service."""
import argparse
import http.client
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8765")
    args = p.parse_args()
    def get(path):
        with urllib.request.urlopen(args.base + path, timeout=20) as r:
            return r.read()
    ready_deadline = time.monotonic() + 30
    while True:
        try:
            assert json.loads(get("/api/health"))["model_available"]
            break
        except (OSError, http.client.RemoteDisconnected):
            if time.monotonic() >= ready_deadline:
                raise
            time.sleep(.5)
    assert b'MaskCheck' in get("/")
    for mode, source in [("image", ROOT / "BuildApp/samples/anh-mau.jpg"),
                         ("video", ROOT / "deploy/.space-build/samples/video-ngan.mp4")]:
        request = urllib.request.Request(
            args.base + f"/api/jobs?mode={mode}&device=cpu&conf=0.35&ext={source.suffix}",
            data=source.read_bytes(), headers={"Content-Type": "application/octet-stream"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            key = json.load(response)["id"]
        deadline = time.monotonic() + 100
        while True:
            job = json.loads(get(f"/api/jobs/{key}"))
            if job["state"] == "error":
                raise AssertionError(job["error"])
            if job["state"] == "done":
                break
            assert time.monotonic() < deadline, "Job timed out"
            time.sleep(.3)
        result = job["result"]
        media = get(result["media"])
        if mode == "image":
            assert result["summary"]["with_mask"] == result["summary"]["without_mask"] == 2
            assert media.startswith(b'\x89PNG')
        else:
            assert result["frames"] > 0 and len(media) > 1000
            assert b'second,with_mask,without_mask,total,rate' in get(result["csv"])
        print(f"PASS: Docker {mode}: {result['summary']}", flush=True)
    try:
        urllib.request.urlopen(urllib.request.Request(args.base + "/api/jobs?mode=image&device=cpu&conf=0.35&ext=.exe", data=b"x"))
        raise AssertionError("Invalid upload accepted")
    except urllib.error.HTTPError as e:
        assert e.code == 415
    print("PASS: health, web assets, PNG, WebM, CSV and invalid-upload handling")


if __name__ == "__main__":
    main()
